import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_control import intervene
from stage4_llava import mismatch_map


class Stage4ControlTests(unittest.TestCase):
    def setUp(self):
        self.config = {"revis_alpha": 1.1, "affine_fixed_step": 0.5}
        self.w = torch.tensor([0.0, 1.0], dtype=torch.float64)
        self.h = torch.zeros(2, dtype=torch.float16)
        self.basis = torch.tensor([[1.0], [0.0]], dtype=torch.float64)

    def apply(self, method, theta, rho=2.5, enabled=True):
        return intervene(
            self.h, self.w, self.w.float(), theta, 0.5, rho,
            self.basis, self.basis, method, self.config, enabled=enabled,
        )

    def test_exact_safe_and_reachable_writes(self):
        unchanged, safe = self.apply("image-strict", theta=-0.125)
        self.assertTrue(torch.equal(unchanged, self.h))
        self.assertEqual(safe["status"], "safe")
        edited, trace = self.apply("image-strict", theta=0.125)
        self.assertEqual(edited.tolist(), [0.0, 0.125])
        self.assertEqual(trace["status"], "applied")
        self.assertEqual(trace["B_after"], 0.0)
        self.assertEqual(trace["current_image_projection_change"], 0.0)

    def test_rounding_violation_is_recorded_without_applying_it(self):
        self.h = torch.ones(2, dtype=torch.float16)
        self.w = torch.tensor([1.0, 0.0], dtype=torch.float64)
        self.basis = torch.ones(2, 1, dtype=torch.float64) / math.sqrt(2)
        edited, trace = self.apply("image-strict", theta=1.0025, rho=0.0036)
        self.assertTrue(torch.equal(edited, self.h))
        self.assertTrue(trace["candidate_trigger"])
        self.assertFalse(trace["actual_trigger"])
        self.assertEqual(trace["plan"]["status"], "applied")
        self.assertEqual(set(trace["rejection_reasons"]), {"visual_budget", "total_budget"})
        self.assertGreater(trace["attempted_current_image_projection"], 0.0)
        self.assertEqual(trace["current_image_projection_change"], 0.0)

    def test_zero_budget_and_explicit_disable(self):
        for method in ("image-strict", "random-strict", "mismatch-strict", "unprotected-min", "affine-fixed"):
            with self.subTest(method=method):
                edited, trace = self.apply(method, theta=0.1, rho=0)
                self.assertTrue(torch.equal(edited, self.h))
                self.assertEqual(trace["status"], "total_unreachable")
        _, trace = self.apply("revis-formula", theta=0.1, enabled=False)
        self.assertEqual(trace["status"], "disabled")

    def test_fixed_step_can_leave_the_affine_boundary_unsatisfied(self):
        edited, trace = self.apply("affine-fixed", theta=1.0)
        self.assertEqual(edited.tolist(), [0.0, 0.5])
        self.assertEqual(trace["B_after"], -0.5)
        self.assertTrue(trace["actual_trigger"])
        self.assertFalse(trace["writeback"]["boundary_met"])

    def test_mismatch_is_a_reproducible_derangement(self):
        items = ["b", "a", "c", "d", "f", "c"]
        mapping = mismatch_map(items, 42)
        self.assertEqual(mapping, mismatch_map(reversed(items), 42))
        self.assertEqual(set(mapping), set(mapping.values()))
        self.assertTrue(all(a != b for a, b in mapping.items()))


if __name__ == "__main__":
    unittest.main()
