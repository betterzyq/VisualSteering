import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from stage6_metrics import pair_clusters, pair_groups, pair_result, paired_intervals, parsed, qa_result
from stage6_extensions import seed_chair_lengths
from stage6_score import FROZEN
from check_stage0 import sha256
from stage1_data import atomic_write, jsonl, save_json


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

    def test_longer_caption_budget_reuses_only_naturally_ended_output(self):
        engine = SimpleNamespace(model=SimpleNamespace(generation_config=SimpleNamespace(
            forced_eos_token_id=None, max_time=None, eos_token_id=2,
        )), processor=SimpleNamespace(decode=lambda tokens, **_: " ".join(map(str, tokens))))
        rows = [{"id": "chair:1"}, {"id": "chair:2"}]
        records = [{**sample, "status": "ok", "generated_token_ids": tokens, "trace": [{}] * len(tokens),
                    "answer": engine.processor.decode(tokens), "prompt_ids_sha256": "prompt",
                    "pixel_tensor_sha256": "pixels", "visual_prefix_sha256": "prefix"}
                   for sample, tokens in zip(rows, ([7, 2], [7, 8, 9, 10]))]
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            source, output = path / "source", path / "output"
            atomic_write(source / "chair/baseline/results.jsonl", jsonl(records))
            save_json(source / "chair/protocol.json", {"freeze_sha256": sha256(FROZEN)})
            with patch("stage6_extensions.execute_case", return_value=records[0]) as replay:
                seed_chair_lengths(engine, path, {}, rows, output, "chair-8-baseline",
                                   {"method": "baseline", "caption_max_new_tokens": 8}, [source], 4)
                replay.assert_called_once()
            self.assertTrue((output / "cases/chair-1.pt").is_file())
            self.assertFalse((output / "cases/chair-2.pt").exists())


if __name__ == "__main__":
    unittest.main()
