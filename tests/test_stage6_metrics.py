import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from stage6_metrics import pair_clusters, pair_groups, pair_result, paired_intervals, parsed, qa_result


class FormalMetricsTest(unittest.TestCase):
    def test_qa_unknown_is_neither_a_true_negative_nor_dropped(self):
        rows = [
            parsed({"id": "1", "text": "q", "image_id": 1, "task": "qa", "label": "no",
                    "answer": "I cannot tell.", "status": "ok"}),
            parsed({"id": "2", "text": "q", "image_id": 1, "task": "qa", "label": "yes",
                    "answer": "Yes.", "status": "ok"}),
        ]
        baseline = {row["id"]: {**row, "prediction": "no"} for row in rows}
        scores, clusters, terms = qa_result(rows, baseline)
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertEqual(scores["refusals"], 1)
        self.assertEqual(scores["tn"], 0)
        self.assertEqual(scores["corruption"], 1)
        self.assertEqual(scores["correction"], 1)
        self.assertEqual(clusters, [1, 1])
        self.assertEqual(terms["f1"], [(0, 0), (2, 2)])

    def test_pair_cluster_is_transitive_and_failed_side_counts_as_corruption(self):
        rows = [{"id": f"{pair}:{label}", "pair_id": pair, "label": label, "status": "ok",
                 "prediction": label, "image_id": image, "image_sha256": str(image), "refusal": False}
                for pair, images in zip("abc", ((1, 2), (2, 3), (4, 3)))
                for label, image in zip(("yes", "no"), images)]
        self.assertEqual(len(set(pair_clusters(pair_groups(rows)))), 1)
        baseline = {row["id"]: row for row in rows}
        failed = [{**rows[0], "status": "inference_error"}, *rows[1:]]
        scores, _, _ = pair_result(failed, baseline)
        self.assertEqual(scores["covered_pairs"], 2)
        self.assertEqual(scores["both_correct_rate"], 2 / 3)
        self.assertEqual(scores["corruption_rate"], 1 / 3)

    def test_bootstrap_sums_numerators_and_denominators_before_division(self):
        candidate = {"CHAIRi": [(1, 2), (0, 6), (0, 0)]}
        reference = {"CHAIRi": [(1, 2), (2, 6), (0, 0)]}
        result = paired_intervals([1, 1, 2], candidate, reference, replicates=10000, seed=42)["CHAIRi"]
        self.assertEqual(result["difference"], -0.25)
        self.assertEqual(result["percentile_95"], [-0.25, -0.25])
        self.assertLess(result["valid_replicates"], 10000)


if __name__ == "__main__":
    unittest.main()
