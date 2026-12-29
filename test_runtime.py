import unittest
from unittest import mock
from types import SimpleNamespace
import json
import tempfile
from pathlib import Path

import torch
from torch import nn

import runtime


class RuntimeTests(unittest.TestCase):
    def test_phrase_positions_preserve_missing_segments_and_int64_output(self):
        index = torch.tensor([[0, 0, 1, 1]])
        positions = torch.tensor([[0, 1, 2046, 2047]])
        for op, sentinel in (("amin", 2048), ("amax", -1)):
            initial = torch.full((1, 3), sentinel)
            expected = initial.scatter_reduce(1, index, positions, reduce=op)
            with runtime._PhrasePositions():
                actual = initial.scatter_reduce(1, index, positions, reduce=op)
            torch.testing.assert_close(actual, expected)

    def test_tiny_merged_checkpoint_order(self):
        import numpy as np
        import rank
        from transformers import Qwen3Config, Qwen3Model
        from safetensors.torch import save_file
        from weave.model import WeaveConfig, WeaveModel
        from weave import Weave

        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1
            vocab_size = 128

            def encode(self, text, add_special_tokens=False):
                return [10 + len(word) % 100 for word in str(text).split()] or [10]

        qcfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=8)
        config = {"hidden_size": 32, "pair_dim": 16, "num_pairformer_layers": 1,
                  "pairformer_heads": 4, "dropout": 0.0, "cross_start_layer": 0,
                  "merged_lora": True, "lora_r": 0, "use_phrase_cross_scorer": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            backbone = Qwen3Model(qcfg).to(torch.bfloat16)
            backbone.save_pretrained(path / "backbone")
            config_path = path / "backbone" / "config.json"
            raw = json.loads(config_path.read_text())
            raw.pop("rope_theta", None)
            raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 1000000}
            config_path.write_text(json.dumps(raw))
            (path / "meta.json").write_text(json.dumps(config))
            wm = WeaveModel(backbone, WeaveConfig(**{
                k: v for k, v in config.items() if k in WeaveConfig.__dataclass_fields__
            }))
            head = {n: p.detach().contiguous() for n, p in wm.named_parameters()
                    if not n.startswith("backbone.") or "weave_" in n}
            save_file(head, path / "weave_head.safetensors")
            with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                engine = runtime.load_model(str(path), "cpu")
            self.assertIsInstance(engine, Weave)
            self.assertEqual(engine.model.backbone.config.rope_theta, 1000000)
            self.assertEqual(engine.model.backbone.embed_tokens.weight.dtype, torch.bfloat16)
            self.assertIsInstance(engine.model._unwrap_qwen3_core().layers[0].self_attn.q_proj, nn.Linear)
            result = engine.order(["red", "blue"], "sort colors")
            self.assertEqual(len(result.ranking), 2)
            native = rank.rank(engine, ["red", "blue"], "sort colors", "fast")
            np.testing.assert_allclose(native["comparability"], result.comparable_matrix, atol=1e-6)
            probabilities = 1 / (1 + np.exp(-np.array(native["logits"])))
            np.testing.assert_allclose(probabilities, result.matrix, atol=1e-6)
            for device, available in (("cuda", torch.cuda.is_available()),
                                      ("mps", torch.backends.mps.is_available())):
                if not available:
                    continue
                with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                    accelerated = runtime.load_model(str(path), device)
                result = accelerated.order(["red", "blue"], "sort colors")
                self.assertEqual(len(result.ranking), 2)
                self.assertEqual(accelerated.model.backbone.embed_tokens.weight.device.type, "cpu")

    def test_checkpoint_rope_parameters_override_old_transformers_default(self):
        config = SimpleNamespace(rope_theta=10000.0)
        runtime._rope_config(config, {"rope_parameters": {"rope_type": "default", "rope_theta": 1000000}})
        self.assertEqual(config.rope_theta, 1000000.0)

    def test_conflicting_rope_values_fail(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            runtime._rope_config(SimpleNamespace(), {
                "rope_theta": 10000, "rope_parameters": {"rope_theta": 1000000}
            })

    def test_unknown_device_is_rejected(self):
        with self.assertRaises(ValueError):
            runtime.load_model("unused", "auto")

    def test_unavailable_device_is_not_fallback(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                runtime.load_model("unused", "cuda")

    def test_stream_restores_parameters_even_on_failure(self):
        layer = nn.Linear(3, 2).to(dtype=torch.bfloat16)
        original = layer.weight
        runtime._stream_module(layer, torch.device("cpu"))
        with self.assertRaises(RuntimeError):
            layer(torch.ones(1, 4))
        self.assertIs(layer.weight, original)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)

    def test_cuda_stages_bf16_before_expansion(self):
        layer = nn.Linear(4, 2, bias=False).bfloat16()
        expected = layer.weight.float()
        device = torch.device("cuda")
        runtime._stream_module(layer, device)
        with mock.patch.object(nn.Parameter, "to", return_value=expected) as transfer:
            layer(torch.ones(1, 4))
        transfer.assert_called_once_with(device=device, dtype=torch.float32, non_blocking=True)

    def test_stream_matches_float_linear_and_restores(self):
        layer = nn.Linear(3, 2).to(dtype=torch.bfloat16)
        original = layer.weight
        expected = nn.functional.linear(torch.ones(1, 3), layer.weight.float(), layer.bias.float())
        runtime._stream_module(layer, torch.device("cpu"))
        # Other hooks and state_dict readers must see the original mapped weight.
        layer.register_forward_pre_hook(lambda mod, args: self.assertIs(mod.weight, original))
        actual = layer(torch.ones(1, 3))
        torch.testing.assert_close(actual, expected)
        self.assertIs(layer.weight, original)

    def test_embedding_gathers_on_cpu_without_transferring_weight(self):
        layer = nn.Embedding(10, 3).to(dtype=torch.bfloat16)
        original = layer.weight
        ids = torch.tensor([[2, 4, 2]])
        expected = layer(ids).float()
        runtime._stream_embedding(layer, torch.device("cpu"))
        with mock.patch.object(nn.Parameter, "to", side_effect=AssertionError("weight transferred")):
            actual = layer(ids)
        torch.testing.assert_close(actual, expected)
        self.assertIs(layer.weight, original)


if __name__ == "__main__":
    unittest.main()
