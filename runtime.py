"""Memory-conscious inference for the local, merged Weave checkpoint.

CUDA and MPS stream individual backbone projections from memory-mapped CPU weights.
This is inference-only and calls on the same instance must not overlap.
"""
from __future__ import annotations

import inspect
import json
import types
from pathlib import Path

import torch
from torch import nn


def _stream_module(module: nn.Module, device: torch.device) -> None:
    """Stage a projection for one call, restoring the original mapped parameters."""
    originals = dict(module._parameters)
    active = False

    def before(mod, args):
        nonlocal active
        if active:
            raise RuntimeError("Concurrent use of a streamed model is not supported")
        active = True
        try:
            for name, parameter in originals.items():
                if parameter is not None:
                    mod._parameters[name] = nn.Parameter(
                        parameter.to(device=device, dtype=torch.float32), requires_grad=False
                    )
        except BaseException:
            mod._parameters.update(originals)
            active = False
            raise

    def after(mod, args, output):
        nonlocal active
        mod._parameters.update(originals)
        active = False

    module.register_forward_pre_hook(before)
    module.register_forward_hook(after, always_call=True)


def _pascal_attention(model):
    """Give this model upstream's dense attention with math SDPA, not CUDA-only kernels."""
    import weave.model as wm

    # Upstream explicitly forces memory-efficient SDPA, which is unavailable on
    # Pascal. Clone only these functions with that choice changed, without
    # mutating the imported module or changing PyTorch's process-wide settings.
    namespace = dict(vars(wm))
    for name in ("_run_own_sdpa_chunked", "_sdpa_efficient_with_bool_mask",
                 "_make_weave_qwen3_attn_forward"):
        source = inspect.getsource(getattr(wm, name))
        if "SDPBackend.EFFICIENT_ATTENTION" not in source:
            raise RuntimeError(f"Unsupported upstream Weave attention implementation: {name}")
        source = source.replace("SDPBackend.EFFICIENT_ATTENTION", "SDPBackend.MATH")
        exec(compile(source, inspect.getsourcefile(wm) or "<weave>", "exec"), namespace)
    factory = namespace["_make_weave_qwen3_attn_forward"]
    for layer in model._unwrap_qwen3_core().layers:
        attn = layer.self_attn
        attn.forward = types.MethodType(factory(attn.forward, attn._weave_enable_cross), attn)


def _rope_config(config, raw):
    """Bridge newer checkpoint RoPE metadata to Transformers 4.57's Qwen3."""
    rope = raw.get("rope_parameters")
    if rope is None:
        return config
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        raise ValueError("Unsupported checkpoint rope_parameters")
    theta = rope.get("rope_theta")
    if not isinstance(theta, (int, float)) or isinstance(theta, bool) or not 0 < theta < float("inf"):
        raise ValueError("Invalid checkpoint rope_theta")
    if "rope_theta" in raw and raw["rope_theta"] != theta:
        raise ValueError("Conflicting checkpoint rope_theta values")
    config.rope_theta = float(theta)
    return config


def load_model(path: str, device: str):
    """Load a local merged Weave checkpoint; never silently change devices.

    CPU keeps the backbone BF16 and memory mapped. CUDA uses FP32 projections
    streamed from CPU, with FP32 relational heads. MPS uses the same streaming.
    Sequence-dependent activations are not bounded by this loader.
    """
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Unsupported device {device!r}") from exc
    if dev.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device {device!r}")
    if dev.type in ("cpu", "mps") and dev.index is not None:
        raise ValueError(f"Indexed {dev.type.upper()} devices are not supported")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {dev.index} is not available")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")

    from weave import Weave
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from weave.engine import _validate_calibration
    from weave.model import WeaveConfig, WeaveModel

    ckpt = Path(path)
    meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
    backbone_dir = ckpt / "backbone"
    if not meta.get("merged_lora") or (ckpt / "lora_adapter" / "adapter_model.safetensors").exists():
        raise ValueError("Loader requires a merged standalone checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(backbone_dir, local_files_only=True)
    raw_config = json.loads((backbone_dir / "config.json").read_text(encoding="utf-8"))
    backbone_config = _rope_config(
        AutoConfig.from_pretrained(backbone_dir, local_files_only=True), raw_config
    )
    base = AutoModel.from_pretrained(
        backbone_dir, config=backbone_config, dtype=torch.bfloat16, local_files_only=True
    )
    config = {k: v for k, v in meta.items() if k in WeaveConfig.__dataclass_fields__}
    config.setdefault("hidden_size", int(base.config.hidden_size))
    config.setdefault("dropout", 0.0)
    model = WeaveModel(base, WeaveConfig(**config), patch_backbone=True)
    head_path = ckpt / "weave_head.safetensors"
    head = load_file(str(head_path))
    params = dict(model.named_parameters())
    cross = ("weave_cross_gate", "weave_null_key", "weave_null_cnt",
             "weave_null_bias", "weave_ssmax_scale", "weave_len_bias")
    expected = {name for name in params if not name.startswith("backbone.") or any(x in name for x in cross)}
    missing = expected - set(head) - {"link_nm_log_scale", "link_nm_bias"}
    unexpected = set(head) - expected
    if missing or unexpected:
        raise RuntimeError(f"Head checkpoint mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}")
    with torch.no_grad():
        for name, value in head.items():
            if params[name].shape != value.shape:
                raise RuntimeError(f"Head shape mismatch for {name}")
            params[name].copy_(value)
    del head
    model.eval()
    engine = Weave(model=model, tokenizer=tokenizer, device="cpu")
    for name in ("signed_calibration", "verb_calibration"):
        file = ckpt / f"{name}.json"
        if file.is_file():
            data = json.loads(file.read_text(encoding="utf-8"))
            if name == "signed_calibration":
                data = _validate_calibration(data)
            elif not isinstance(data, dict):
                raise ValueError(f"{file} must contain an object")
            setattr(engine, name, data)

    if dev.type in ("cuda", "mps"):
        # Only the large projections are offloaded; small norms, gates, rotary
        # buffers and relational heads remain on the requested device.
        for name, child in model.named_children():
            if name != "backbone":
                child.to(dev)
        for name, parameter in model.named_parameters(recurse=False):
            parameter.data = parameter.data.to(dev)
        for module in model.backbone.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                _stream_module(module, dev)
            else:
                for name, parameter in module.named_parameters(recurse=False):
                    parameter.data = parameter.data.to(device=dev, dtype=torch.float32)
                for name, buffer in module.named_buffers(recurse=False):
                    if buffer is not None:
                        module._buffers[name] = buffer.to(dev)
        if dev.type == "cuda":
            _pascal_attention(model)
        model.set_attention_backend("reference")
        engine.device = dev
    return engine
