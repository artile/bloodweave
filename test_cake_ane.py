import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace as NS

import cake_ane

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


class ExperimentTests(unittest.TestCase):
    def test_projection_key(self):
        self.assertEqual(
            cake_ane.projection_key(3, "q"),
            "layers.3.self_attn.q_proj.weight",
        )
        with self.assertRaises(ValueError):
            cake_ane.projection_key(-1, "q")
        with self.assertRaises(ValueError):
            cake_ane.projection_key(0, "bad")

    def test_reads_only_requested_tensor(self):
        handle = MagicMock()
        tensor = MagicMock()
        tensor.ndim = 2
        handle.keys.return_value = ["layers.0.self_attn.v_proj.weight"]
        handle.get_tensor.return_value = tensor
        opener = MagicMock()
        opener.return_value.__enter__.return_value = handle
        with patch("cake_ane.safe_open", opener):
            result = cake_ane.load_weight("weights.safetensors", 0, "v")
        self.assertIs(result, tensor)
        handle.get_tensor.assert_called_once_with("layers.0.self_attn.v_proj.weight")
        opener.assert_called_once_with("weights.safetensors", framework="pt", device="cpu")

    def test_missing_and_bad_shape(self):
        handle = MagicMock()
        opener = MagicMock()
        opener.return_value.__enter__.return_value = handle
        with patch("cake_ane.safe_open", opener):
            handle.keys.return_value = []
            with self.assertRaisesRegex(ValueError, "not found"):
                cake_ane.load_weight("x", 0, "q")
            handle.keys.return_value = [cake_ane.projection_key(0, "q")]
            handle.get_tensor.return_value.ndim = 1
            with self.assertRaisesRegex(ValueError, "2-D"):
                cake_ane.load_weight("x", 0, "q")

    def test_positive_integer(self):
        self.assertEqual(cake_ane.positive_int("3"), 3)
        with self.assertRaises(ValueError):
            cake_ane.positive_int("0")

    def test_compute_plan_reports_projection_and_nested_ops(self):
        conv = NS(operator_name="conv", outputs=[NS(name="conv_out")], blocks=[])
        matmul = NS(operator_name="matmul", outputs=[NS(name="mm")], blocks=[])
        other = NS(operator_name="cond", outputs=[], blocks=[NS(operations=[matmul])])
        plan = NS(
            model_structure=NS(program=NS(functions={"main": NS(block=NS(operations=[conv, other]))})),
            get_compute_device_usage_for_mlprogram_operation=lambda op: NS(
                preferred_compute_device=NS() if op is conv else None
            ),
        )
        model = NS(get_compiled_model_path=lambda: "model.mlmodelc")
        loader = MagicMock(return_value=plan)
        ct = NS(models=NS(compute_plan=NS(MLComputePlan=NS(load_from_path=loader))),
                ComputeUnit=NS(CPU_AND_NE="cpu_ne"))
        result = cake_ane.compute_plan_summary(ct, model)
        self.assertIn("conv (conv_out): SimpleNamespace", result)
        self.assertIn("matmul (mm): unknown", result)
        loader.assert_called_once_with("model.mlmodelc", compute_units="cpu_ne")

    def test_compute_plan_unavailable_or_no_projection(self):
        self.assertIn("unavailable", cake_ane.compute_plan_summary(NS(), NS()))
        plan = NS(model_structure=NS(program=NS(functions={"main": NS(block=NS(operations=[]))})))
        ct = NS(models=NS(compute_plan=NS(MLComputePlan=NS(load_from_path=lambda *a, **k: plan))),
                ComputeUnit=NS(CPU_AND_NE=1))
        self.assertIn("no projection", cake_ane.compute_plan_summary(ct, NS(get_compiled_model_path=lambda: "x")))

    def test_adapter_rejects_bad_inputs_before_prediction(self):
        adapter = cake_ane.CoreMLProjection(NS(), (1, 8, 4), 3)
        tensor = NS(device=NS(type="cpu"), shape=(1, 7, 4), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "shape"):
            adapter(tensor)
        tensor.shape = (1, 8, 4)
        tensor.requires_grad = True
        with self.assertRaisesRegex(ValueError, "grad"):
            adapter(tensor)
        tensor.requires_grad = False
        tensor.device.type = "cuda"
        with self.assertRaisesRegex(ValueError, "CPU"):
            adapter(tensor)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_adapter_layout_parity_and_dtype(self):
        weight = torch.tensor([[1., 2., 3.], [-1., 4., 2.]])

        class Model:
            def predict(self, inputs):
                packed = torch.from_numpy(inputs["hidden_states"])
                self.shape = tuple(packed.shape)
                return {"projected": F.conv2d(packed, weight[:, :, None, None]).numpy()}

        model = Model()
        adapter = cake_ane.CoreMLProjection(model, (2, 5, 3), 2)
        x = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3).to(torch.bfloat16)
        actual = adapter(x)
        expected = F.linear(x.float(), weight).to(x.dtype)
        self.assertEqual(model.shape, (2, 3, 1, 5))
        self.assertEqual(actual.dtype, x.dtype)
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "floating point"):
            adapter(x.int())


if __name__ == "__main__":
    unittest.main()
