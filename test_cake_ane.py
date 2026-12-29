import unittest
from unittest.mock import MagicMock, patch

import cake_ane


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


if __name__ == "__main__":
    unittest.main()
