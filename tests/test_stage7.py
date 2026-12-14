import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from stage6_score import caption_result
from stage7_cases import checks
from stage7_profile import summarize
from stage7_mme import mme_intervals
from stage6_mme import COGNITION, PERCEPTION


class Stage7Tests(unittest.TestCase):
    def test_caption_events_use_same_detector_and_denominator_as_scores(self):
        evaluator = SimpleNamespace(
            imid_to_objects={1: {"dog"}, 2: {"cat"}},
            caption_to_words=lambda text: (None, text.split()),
            compute_chair=lambda samples: {"CHAIRi": 1 / 3, "CHAIRs": 0.5},
        )
        rows = [{"id": i, "image_id": i, "status": "ok", "answer": text,
                 "generated_token_ids": [1], "trace": [{"actual_trigger": True}]}
                for i, text in [(1, "dog"), (2, "cat bear")]]
        base = {1: {**rows[0], "answer": "dog bear"}, 2: {**rows[1], "answer": "cat"}}
        events = []
        metrics, _, _ = caption_result(rows, base, evaluator, evaluator.imid_to_objects, events=events)
        self.assertEqual([e["change"] for e in events], ["corrected", "introduced"])
        self.assertEqual(events[0]["invalid_before"], ["bear"])
        self.assertEqual(events[1]["invalid_after"], ["bear"])
        self.assertEqual(metrics["object_mentions"], 3)
        self.assertEqual(metrics["object_recall"], 1)

    def test_writeback_requires_shared_prefill_and_visual_rejection(self):
        step = {"phase": "prefill", "B_before": -0.5, "actual_trigger": True, "visual_projection_change": 0.1}
        row = {"answer": "yes", "image_id": 10, "prompt_ids_sha256": "p", "trace": [step]}
        other = {**row, "trace": [{**step, "actual_trigger": False, "rejection_reasons": ["visual_budget"]}]}
        self.assertEqual(checks({"a": row}, {"a": other})["rescued_ids"], ["a"])
        other["trace"][0]["rejection_reasons"] = ["boundary"]
        self.assertEqual(checks({"a": row}, {"a": other})["count"], 0)
        other["prompt_ids_sha256"] = "q"
        with self.assertRaises(ValueError):
            checks({"a": row}, {"a": other})

    def test_mme_draws_keep_every_question_for_shared_image(self):
        rows = [{"image_sha256": "shared", "image_id": 1, "question_id": "same", "category": task,
                 "status": "ok", "refusal": False, "label": answer, "answer": answer}
                for task in PERCEPTION + COGNITION for answer in ("yes", "no")]
        changed = [{**rows[0], "answer": "no"}, *rows[1:]]
        result = mme_intervals({"baseline": rows, "image-protected": changed, "revis-formula": rows},
                               seed=42, replicates=100)
        self.assertEqual(result["clusters"], 1)
        difference = result["paired_intervals"]["image-protected - baseline"]
        self.assertEqual(difference["total"]["percentile_95"], [-150.0, -150.0])
        self.assertEqual(difference["cognition"]["difference"], 0.0)

    def test_nested_profile_separates_candidate_positions(self):
        record = {"phase": "decode", "forward": 5, "other_forward": 4, "controller": 1, "solver": 0,
                  "audit": 0, "projection_checks": 0, "candidate": False}
        result = summarize([{"timings": [record, record, {**record, "phase": "prefill",
                                                         "candidate": True, "solver": 0.4}]}])
        self.assertEqual(result["candidate"]["solver"], 0.4)
        self.assertEqual(result["noncandidate"]["n"], 2)
        self.assertEqual(result["decode"]["solver"], 0)
