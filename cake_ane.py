"""One Weave backbone attention projection: PyTorch CPU vs Core ML.

Requires torch, numpy, safetensors, and (on macOS) coremltools. This is a
standalone projection experiment, not a Weave inference implementation.
Layout guidance: https://machinelearning.apple.com/research/neural-engine-transformers
"""

import argparse
import sys


def safe_open(*args, **kwargs):
    from safetensors import safe_open as open_safetensors

    return open_safetensors(*args, **kwargs)


def projection_key(layer, projection):
    if layer < 0 or projection not in ("q", "k", "v", "o"):
        raise ValueError("layer must be nonnegative and projection one of q, k, v, o")
    return f"layers.{layer}.self_attn.{projection}_proj.weight"


def load_weight(path, layer, projection):
    key = projection_key(layer, projection)
    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        if key not in tensors.keys():
            raise ValueError(f"tensor {key!r} not found in {path}")
        weight = tensors.get_tensor(key)
    if weight.ndim != 2:
        raise ValueError(f"{key} must be a 2-D weight matrix, got {weight.ndim}-D")
    return weight


def positive_int(value):
    number = int(value)
    if number < 1:
        raise ValueError("must be a positive integer")
    return number


def compute_plan_summary(ct, model):
    """Describe preferred devices, not observed execution, for projection ops."""
    try:
        plan = ct.models.compute_plan.MLComputePlan.load_from_path(
            model.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE
        )
        program = plan.model_structure.program
        if program is None:
            return "unavailable (not an ML program)"
        lines = []

        def visit(block):
            for op in block.operations:
                if op.operator_name in ("conv", "linear", "matmul"):
                    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                    device = usage.preferred_compute_device if usage is not None else None
                    name = ", ".join(output.name for output in op.outputs) or "unnamed"
                    lines.append(f"{op.operator_name} ({name}): {type(device).__name__ if device is not None else 'unknown'}")
                for nested in op.blocks:
                    visit(nested)

        for function in program.functions.values():
            visit(function.block)
        return "; ".join(lines) if lines else "no projection operation found in compute plan"
    except Exception as exc:
        return f"unavailable ({type(exc).__name__}: {exc})"


class CoreMLProjection:
    """Inference-only callable: CPU torch [batch, tokens, in] -> [batch, tokens, out].

    Construct with build_projection; shapes are fixed at conversion time.
    The callable is not an nn.Module and is not differentiable.
    """

    def __init__(self, model, input_shape, out_features):
        self.model = model
        self.input_shape = tuple(input_shape)
        self.out_features = out_features

    def __call__(self, x):
        if x.device.type != "cpu":
            raise ValueError("input must be on CPU")
        if tuple(x.shape) != self.input_shape:
            raise ValueError(f"expected input shape {self.input_shape}, got {tuple(x.shape)}")
        if x.requires_grad:
            raise ValueError("input must not require grad; this is inference only")
        if not x.is_floating_point():
            raise ValueError("input must be floating point")
        import torch

        # Apple recommends channels-first B,C,1,S and 1x1 conv for ANE.
        packed = x.detach().float().permute(0, 2, 1).unsqueeze(2).contiguous().numpy()
        result = self.model.predict({"hidden_states": packed})["projected"]
        output = torch.from_numpy(result)
        expected = (self.input_shape[0], self.out_features, 1, self.input_shape[1])
        if tuple(output.shape) != expected:
            raise ValueError(f"unexpected Core ML output shape {tuple(output.shape)}, expected {expected}")
        return output.squeeze(2).permute(0, 2, 1).contiguous().to(dtype=x.dtype)


def build_projection(weight, batch, tokens):
    """Convert a bias-free 2-D torch weight to a fixed-shape CoreMLProjection.

    Weight is [out_features, in_features]; CPU inference only. Conversion and
    prediction require macOS, Core ML, torch and numpy. No fallback is implied.
    """
    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn.functional as F

    if weight.ndim != 2 or min(weight.shape) < 1 or batch < 1 or tokens < 1:
        raise ValueError("weight must be nonempty and 2-D; batch and tokens must be positive")
    if not hasattr(ct.ComputeUnit, "CPU_AND_NE"):
        raise RuntimeError("coremltools lacks CPU_AND_NE; use a newer coremltools and macOS 13+")
    weight = weight.detach().cpu().float().contiguous()

    class Projection(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.register_buffer("weight", w[:, :, None, None])

        def forward(self, x):
            return F.conv2d(x, self.weight)

    shape = (batch, weight.shape[1], 1, tokens)
    example = torch.zeros(shape, dtype=torch.float32)
    traced = torch.jit.trace(Projection(weight).eval(), example)
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="hidden_states", shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="projected", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    return CoreMLProjection(model, (batch, tokens, weight.shape[1]), weight.shape[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=".weights/backbone/model.safetensors")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projection", choices=("q", "k", "v", "o"), default="q")
    parser.add_argument("--tokens", type=positive_int, default=8)
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.layer < 0 or args.atol < 0 or args.rtol < 0:
        parser.error("layer and tolerances must be nonnegative")
    if sys.platform != "darwin":
        parser.error("Core ML prediction requires macOS on Apple Silicon")

    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn.functional as F

    weight = load_weight(args.weights, args.layer, args.projection).float().contiguous()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((1, args.tokens, weight.shape[1]), generator=generator)
    projection = build_projection(weight, batch=1, tokens=args.tokens)
    with torch.no_grad():
        reference = F.linear(x, weight).numpy()
        actual = projection(x).numpy()
    difference = np.abs(actual - reference)
    passed = bool(np.allclose(actual, reference, atol=args.atol, rtol=args.rtol))
    print(f"tensor: {projection_key(args.layer, args.projection)} {tuple(weight.shape)}")
    print(f"input: {tuple(x.shape)}; Core ML layout (B,C,1,S); float32 CPU reference; Core ML float16 compute")
    print("compute units requested: CPU_AND_NE; actual operation placement: unknown")
    print(f"compute plan preferred devices: {compute_plan_summary(ct, projection.model)}")
    print(f"max absolute error: {difference.max():.6g}; mean absolute error: {difference.mean():.6g}")
    print(f"parity (atol={args.atol}, rtol={args.rtol}): {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
