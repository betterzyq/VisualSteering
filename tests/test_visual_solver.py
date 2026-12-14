import math
import unittest

import torch

from scripts.visual_solver import audit_writeback, solve_visual_protection


def double(values):
    return torch.tensor(values, dtype=torch.float64, device="cpu")


class VisualSolverTests(unittest.TestCase):
    def setUp(self):
        self.h = double([0.0, 0.0])
        self.w = double([0.6, 0.8])
        self.basis = double([[1.0], [0.0]])

    def solve(self, epsilon_v, rho=2.0, *, theta=1.0, w=None, U=None):
        return solve_visual_protection(
            self.h, self.w if w is None else w, theta,
            self.basis if U is None else U, epsilon_v, rho,
        )

    def assert_correction(self, result, expected, *, visual, required=None):
        delta, info = result
        expected = double(expected)
        self.assertEqual(info.status, "applied")
        torch.testing.assert_close(delta, expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(info.score_after, 0.0, places=12)
        self.assertAlmostEqual(info.visual_change, visual, places=12)
        self.assertAlmostEqual(info.actual_norm, expected.norm().item(), places=12)
        self.assertAlmostEqual(info.required_norm, required if required is not None else info.actual_norm)

    def assert_unchanged(self, result, status):
        delta, info = result
        self.assertEqual(info.status, status)
        self.assertTrue(torch.equal(delta, torch.zeros_like(delta)))
        self.assertEqual(info.score_after, info.score_before)
        self.assertEqual(info.actual_norm, 0.0)
        self.assertEqual(info.visual_change, 0.0)
        return info

    def test_safe_and_boundary_are_unchanged(self):
        for theta in (-0.5, 0.0):
            with self.subTest(theta=theta):
                info = self.assert_unchanged(self.solve(0.0, rho=0.0, theta=theta), "safe")
                self.assertEqual(info.score_before, -theta)
                self.assertEqual(info.gap, 0.0)
                self.assertEqual(info.required_norm, 0.0)

    def test_unprotected_reference_and_scale_convention(self):
        self.assert_correction(self.solve(math.inf), [0.6, 0.8], visual=0.6)
        scaled = self.solve(math.inf, theta=3.0, w=3 * self.w)
        self.assert_correction(scaled, [0.6, 0.8], visual=0.6)
        self.assertAlmostEqual(scaled[1].direction_norm, 3.0)
        self.assertEqual(scaled[1].gap, 3.0)

    def test_strict_projection(self):
        result = self.solve(0.0, rho=1.25)
        self.assert_correction(result, [0.0, 1.25], visual=0.0, required=1.25)
        self.assertAlmostEqual(result[1].parallel_norm, 0.6)
        self.assertAlmostEqual(result[1].perpendicular_norm, 0.8)

    def test_soft_cap_inactive(self):
        self.assert_correction(self.solve(0.75), [0.6, 0.8], visual=0.6)

    def test_soft_cap_active(self):
        self.assert_correction(self.solve(0.3), [0.3, 1.025], visual=0.3)

    def test_large_gap_and_insufficient_total_budget(self):
        info = self.assert_unchanged(self.solve(0.0, rho=12.0, theta=10.0), "total_unreachable")
        self.assertEqual(info.score_before, -10.0)
        self.assertEqual(info.gap, 10.0)
        self.assertAlmostEqual(info.required_norm, 12.5)

    def test_zero_budget_rejects_even_tiny_changes(self):
        info = self.assert_unchanged(self.solve(math.inf, rho=0.0, theta=1e-16), "total_unreachable")
        self.assertGreater(info.required_norm, 0.0)

    def test_parallel_direction_requires_visual_budget(self):
        w = double([1.0, 0.0])
        for epsilon in (0.0, 0.9):
            with self.subTest(epsilon=epsilon):
                info = self.assert_unchanged(self.solve(epsilon, w=w), "visual_unreachable")
                self.assertIsNone(info.required_norm)
                self.assertEqual(info.perpendicular_norm, 0.0)
        self.assert_correction(self.solve(1.0, rho=1.0, w=w), [1.0, 0.0], visual=1.0)
        info = self.assert_unchanged(self.solve(1.0, rho=0.99, w=w), "total_unreachable")
        self.assertAlmostEqual(info.required_norm, 1.0)

    def test_full_rank_basis(self):
        U = torch.eye(2, dtype=torch.float64)
        self.assert_unchanged(self.solve(0.0, U=U), "visual_unreachable")
        self.assert_correction(self.solve(1.0, U=U), [0.6, 0.8], visual=1.0)

    def test_orthogonal_direction(self):
        self.assert_correction(self.solve(0.0, w=double([0.0, 1.0])), [0.0, 1.0], visual=0.0)

    def test_empty_basis(self):
        U = torch.empty((2, 0), dtype=torch.float64)
        self.assert_correction(self.solve(0.0, U=U), [0.6, 0.8], visual=0.0)

    def test_nearly_parallel_and_nearly_orthogonal(self):
        self.assert_unchanged(self.solve(0.0, w=double([1.0, 1e-14])), "visual_unreachable")
        self.assert_correction(self.solve(0.0, w=double([1e-14, 1.0])), [0.0, 1.0], visual=0.0)
        # Above the degeneracy threshold the small perpendicular component remains usable.
        self.assert_correction(
            self.solve(0.0, rho=2e7, w=double([1.0, 1e-7])), [0.0, 1e7],
            visual=0.0, required=1e7,
        )

    def test_zero_and_near_zero_directions(self):
        for w in (double([0.0, 0.0]), double([3e-16, 4e-16])):
            with self.subTest(w=w):
                info = self.assert_unchanged(self.solve(0.0, w=w), "invalid_direction")
                self.assertIsNone(info.required_norm)

    def test_invalid_shapes_dtypes_devices_and_basis(self):
        inputs = (
            (self.h[None], self.w, self.basis),
            (self.h, double([1.0]), self.basis),
            (self.h, self.w, double([1.0, 0.0])),
            (self.h, self.w, double([[1.0], [0.0], [0.0]])),
            (self.h, self.w, torch.zeros((2, 3), dtype=torch.float64)),
            (self.h, self.w, double([[1.0, 1.0], [0.0, 0.0]])),
            (self.h, self.w, double([[2.0], [0.0]])),
            (self.h.long(), self.w, self.basis),
            (self.h, self.w.to(device="meta"), self.basis),
            (self.h, self.w.to(dtype=torch.complex128), self.basis),
        )
        for h, w, U in inputs:
            with self.subTest(h=h, w=w, U=U), self.assertRaises(ValueError):
                solve_visual_protection(h, w, 1.0, U, 0.0, 2.0)

    def test_invalid_values(self):
        values = dict(h=self.h, w=self.w, U=self.basis, theta=1.0, epsilon_v=0.0, rho=2.0)
        invalid = (
            ("h", double([math.nan, 0.0])),
            ("w", double([math.inf, 0.0])),
            ("U", double([[1.0], [math.inf]])),
            ("theta", math.nan),
            ("theta", double([1.0])),
            ("theta", True),
            ("epsilon_v", math.nan),
            ("epsilon_v", -math.inf),
            ("epsilon_v", -0.1),
            ("rho", math.inf),
            ("rho", -1.0),
        )
        for key, value in invalid:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                solve_visual_protection(**{**values, key: value})

    def test_float32_basis_keeps_its_span(self):
        U = double([[1.0], [1.0]]) / math.sqrt(2)
        correction, info = self.solve(0.0, w=double([1.0, 0.0]), U=U.float())
        self.assert_correction((correction, info), [1.0, -1.0], visual=0.0)
        torch.testing.assert_close(U.mT @ correction, double([0.0]), atol=1e-12, rtol=0)

    def test_randomized_minimum_norm_against_signed_grid(self):
        generator = torch.Generator(device="cpu").manual_seed(731)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        for trial in range(48):
            size = 6 + trial % 5
            rank = 1 + trial % 3
            U = torch.linalg.qr(torch.randn(size, rank, generator=generator, dtype=torch.float64)).Q
            w = torch.randn(size, generator=generator, dtype=torch.float64)
            w /= w.norm()
            h = torch.randn(size, generator=generator, dtype=torch.float64)
            theta = (w @ h).item() + 0.3 + trial / 31
            epsilon = (0.0, 0.08, 0.4, 1.4)[trial % 4]
            with self.subTest(trial=trial, epsilon=epsilon):
                delta, info = solve_visual_protection(h, w, theta, U, epsilon, 10.0)
                self.assertEqual(info.status, "applied")
                # Search signed protected displacements. The remaining score is
                # supplied along the complement, giving an independent norm bound.
                a = (U.mT @ w).norm().item()
                b = math.sqrt((w @ w).item() - a * a)
                grid = torch.linspace(-epsilon, epsilon, 8193, dtype=torch.float64)
                grid_minimum = (grid.square() + ((info.gap - a * grid) / b).square()).min().sqrt().item()
                self.assertLessEqual(info.actual_norm, grid_minimum + 1e-12)
                self.assertLess(grid_minimum - info.actual_norm, 2e-6)
                self.assertAlmostEqual((w @ (h + delta)).item(), theta, places=11)
                self.assertLessEqual((U.mT @ delta).norm().item(), epsilon + 1e-12)
                self.assertLessEqual(info.actual_norm, 10.0)
                audit = audit_writeback(h, h + delta, w, theta, U, epsilon, 10.0)
                self.assertTrue(audit.boundary_met and audit.total_budget_met and audit.visual_budget_met)
                info_rejected = self.assert_unchanged(
                    solve_visual_protection(h, w, theta, U, epsilon, info.actual_norm * 0.99),
                    "total_unreachable",
                )
                self.assertAlmostEqual(info_rejected.required_norm, info.actual_norm)

    def test_fp16_and_bf16_writeback_measure_the_rounded_state(self):
        w = double([1.0, 0.0])
        U = double([[1.0], [1.0]]) / math.sqrt(2)
        theta, rho = 1.0025, 0.0036
        expected = {
            torch.float16: ([1.0029296875, 0.99755859375], True),
            torch.bfloat16: ([1.0, 0.99609375], False),
        }
        for dtype, (state, boundary_met) in expected.items():
            with self.subTest(dtype=dtype):
                h = torch.ones((2,), dtype=dtype)
                delta, ideal = solve_visual_protection(h, w, theta, U, 0.0, rho)
                self.assertEqual(ideal.status, "applied")
                self.assertEqual(delta.dtype, torch.float64)
                torch.testing.assert_close(delta, double([0.0025, -0.0025]), atol=1e-14, rtol=0)
                self.assertAlmostEqual(ideal.score_after, 0.0, places=14)
                self.assertLess(ideal.visual_change, 1e-14)
                self.assertLess(ideal.actual_norm, rho)

                written = (h.double() + delta).to(dtype)
                self.assertEqual(written.double().tolist(), state)
                seen = audit_writeback(h, written, w, theta, U, 0.0, rho)
                difference = double(state) - h.double()
                self.assertAlmostEqual(seen.score_after, state[0] - theta, places=14)
                self.assertAlmostEqual(seen.actual_norm, difference.norm().item(), places=14)
                self.assertAlmostEqual(seen.visual_change, abs(difference.sum().item()) / math.sqrt(2))
                self.assertEqual(seen.boundary_met, boundary_met)
                self.assertFalse(seen.visual_budget_met)
                self.assertFalse(seen.total_budget_met)
                self.assertTrue(seen.finite)

    def test_exactly_representable_low_precision_writeback(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                h = self.h.to(dtype)
                w = double([0.0, 1.0])
                delta, ideal = solve_visual_protection(h, w, 0.125, self.basis, 0.0, 0.125)
                audit = audit_writeback(h, (h.double() + delta).to(dtype), w, 0.125, self.basis, 0.0, 0.125)
                self.assertEqual(ideal.status, "applied")
                self.assertEqual(audit.score_after, 0.0)
                self.assertTrue(audit.boundary_met and audit.total_budget_met and audit.visual_budget_met)

    def test_nonfinite_low_precision_writeback_is_reported(self):
        h = self.h.half()
        w = double([1.0, 0.0])
        delta, ideal = solve_visual_protection(h, w, 1e5, self.basis, math.inf, 2e5)
        self.assertEqual(ideal.status, "applied")
        seen = audit_writeback(h, (h.double() + delta).half(), w, 1e5, self.basis, math.inf, 2e5)
        self.assertFalse(seen.finite)
        self.assertFalse(seen.boundary_met or seen.total_budget_met or seen.visual_budget_met)
        self.assertIsNone(seen.score_after)


if __name__ == "__main__":
    unittest.main()
