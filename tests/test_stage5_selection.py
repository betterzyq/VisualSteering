from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_control import intervene
from stage5_gate import fit_ridge, score_cutoff
from stage5_freeze import evidence_criteria
from stage5_report import lexicon, mentioned, pair_summary
from stage5_tune import choose_budget


class TestStage5Selection(unittest.TestCase):
    def test_strict_tied_cutoff_respects_false_positive_count(self):
        scores = np.array([0., 1., 2., 3., 3.])
        self.assertEqual(np.count_nonzero(scores > score_cutoff(scores, 0.2)), 0)
        self.assertEqual(np.count_nonzero(scores > score_cutoff(scores, 0.4)), 2)

    def test_probe_direction_increases_factual_score(self):
        states = np.array([[0., 0.], [0., 1.], [0.1, 0.], [0.1, 1.], [2., 0.], [2., 1.]])
        labels = np.array(["TN", "TN", "TP", "TP", "FP", "FP"])
        w, theta, penalty = fit_ridge(states, labels, 0.1)
        self.assertAlmostEqual(np.linalg.norm(w), 1)
        self.assertGreater(penalty, 0)
        self.assertTrue(np.all(states[labels == "FP"] @ w - theta < 0))

    def test_soft_evidence_budget_is_applied_before_true_writeback(self):
        h = torch.zeros(2, dtype=torch.float16)
        w = torch.tensor([1., 0.], dtype=torch.float64)
        basis = w.reshape(-1, 1)
        config = {"revis_alpha": 1.1, "affine_fixed_step": 0.5}
        args = (h, w, w, 0.25, 0.5, 0.5, basis, basis, "image-strict", config)
        self.assertEqual(intervene(*args)[1]["status"], "visual_unreachable")
        edited, record = intervene(*args, epsilon_v=0.25)
        self.assertEqual(edited.tolist(), [0.25, 0.0])
        self.assertTrue(record["writeback"]["visual_budget_met"])
        self.assertEqual(record["current_image_projection_change"], 0.25)

    def test_select_budgets_before_local_rank_comparison(self):
        class Sweep:
            def trial(self, r, rho, eps):
                benefit = int((rho, eps) == (0.03, 0.1))
                return {
                    "rank": r, "rho_ratio": rho, "epsilon_ratio": eps,
                    "counts": {"own_distinct": benefit, "matched": 5, "common": 6},
                }, []

        grid, ranks, selected = choose_budget(
            Sweep(), {"initial_rank": 8, "rank_candidates": [4, 8, 16],
                      "rho_ratios": [0.01, 0.03, 0.06], "epsilon_ratios": [0.0, 0.1, 0.25]},
        )
        self.assertEqual(len(grid), 9)
        self.assertEqual({(r["rho_ratio"], r["epsilon_ratio"]) for r in ranks}, {(0.03, 0.1)})
        self.assertEqual(selected["rank"], 8)

    def test_longest_caption_phrase_and_unique_recall(self):
        labels = lexicon("person, woman\ndog\nhot dog\n", {1: "person", 2: "dog", 3: "hot dog"})
        self.assertEqual(mentioned("Two women beside hot dogs and a hot dog.", labels), {1, 3})

    def test_pair_metrics_keep_missing_pairs_and_independent_logit_gap(self):
        yes = dict(id="a", pair_id="p", label="yes", status="ok", prediction="yes",
                   refusal=False, yes_no_logit_margin=2.0)
        no = dict(id="b", pair_id="p", label="no", status="ok", prediction="no",
                  refusal=False, yes_no_logit_margin=-1.0)
        ref = {"a": yes, "b": no}
        scores = pair_summary([yes, no], 2, ref)
        self.assertEqual(scores["both_correct_rate"], 1)
        self.assertEqual(scores["missing_from_subset"], 1)
        self.assertEqual(scores["mean_positive_minus_negative_logit_margin"], 3.0)

    def test_equal_negative_control_scores_block_evidence_claim(self):
        full = {"qa": {"f1": 0.8}, "pairs": {"both_correct_rate": 0.9}, "caption": {"object_recall": 0.5}}
        entry = {"full": full, "cached_qa_latency": {
            "median_generation_seconds": 1.0, "median_reference_generation_seconds": 1.0,
        }}
        comparison = {"outcomes": dict.fromkeys(
            ("baseline", "image-protected", "mismatch-protected", "random-protected", "unprotected-min"), entry
        )}
        checks = evidence_criteria(comparison, {"selected": {"counts": {"own_distinct": 1}}},
                                   {"object_recall_tolerance": 0.01, "max_relative_latency": 1.3})
        self.assertTrue(checks["matched_distinct_own_image_edit"])
        self.assertFalse(checks["higher_f1_than_both_wrong_basis_controls"])
        self.assertFalse(all(checks.values()))
