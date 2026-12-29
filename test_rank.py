import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

import rank


class RankTests(unittest.TestCase):
    def test_hybrid_substitutes_projection_and_restores_even_on_failure(self):
        import torch
        from torch import nn

        attn = nn.Module()
        attn.q_proj = nn.Linear(2, 2, bias=False)
        original = attn.q_proj
        x = torch.eye(2)
        project = Mock(return_value=x * 3)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with rank.substitute_query(attn, project):
                torch.testing.assert_close(attn.q_proj(x), x * 3)
                raise RuntimeError("abort")
        self.assertIs(attn.q_proj, original)
        project.assert_called_once_with(x)

    def test_valid_room(self):
        texts = json.loads(Path("policy.json").read_text())
        rank.validate(texts, "More hawkish")

    def test_reject_bad_rooms_before_loading(self):
        for items in ("ab", ["a"], [1, 2], [" ", "b"], ["x"] * 201):
            with self.subTest(items=items), self.assertRaises(ValueError):
                rank.validate(items, "Higher")
        with self.assertRaises(ValueError):
            rank.validate(["a", "b"], " ")

    def test_native_matches_independent_weighted_least_squares(self):
        rng = np.random.default_rng(87)
        for n in (2, 3, 19, 200):
            logits = rng.normal(size=(n, n))
            logits -= logits.T
            comp = rng.uniform(size=(n, n))
            comp = np.maximum(comp, comp.T)
            comp[0, 1] = comp[1, 0] = 0
            i, j = np.triu_indices(n, 1)
            w = np.maximum(0.03, comp[i, j] ** 2) ** 0.5
            design = np.eye(n)[i] - np.eye(n)[j]
            expected, *_ = np.linalg.lstsq(design * w[:, None], logits[i, j] * w, rcond=None)
            actual = rank.solve(logits, comp)
            np.testing.assert_allclose(actual, expected, atol=1e-7)
