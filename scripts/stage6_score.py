"""Verify formal artifacts, score the fixed suites, and export paired intervals."""

import argparse
import ast
from collections import Counter
import csv
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import re
from zipfile import ZipFile

from check_stage0 import ROOT, git, sha256
from run_revis_native import external_git
from stage1_data import read_jsonl, load_json, save_json
from stage2_data import coco_index
from stage5_data import CONFIG, stage2_artifacts
from stage5_formal import SUITES, check_formal
from stage5_report import SYNONYMS_SHA, mean, ratio
from stage6_metrics import paired_intervals, pair_result, parsed, qa_result, trigger_result


PROTOCOL = ROOT / "configs/stage6.json"
FROZEN = ROOT / "configs/stage5-frozen.json"
WORD = re.compile(r"\b\w+\b")
ABLATION_NAMES = {"affine-fixed", "image-strict", "image-r4", "image-r16", "image-uncentered"}
TABLE_FIELDS = ("suite", "method", "expected", "generated", "coverage", "failure_rate", "accuracy", "precision", "recall", "f1", "fpr", "yes_ratio",
                "unparseable", "refusals", "correction_rate", "corruption_rate", "CHAIRi", "CHAIRs", "object_recall",
                "object_mentions", "mean_words", "repeated_trigram_fraction", "empty", "both_correct_rate", "correct_flip_rate")


def chair_evaluator(revis, annotations_file, annotations_dir, ids, config):
    path = revis / "utils/chair.py"
    vocabulary = path.with_name("synonyms.txt")
    if external_git(revis, "rev-parse", "HEAD") != config["revis_commit"]:
        raise ValueError("CHAIR evaluator revision changed.")
    if sha256(path) != config["evaluator_sha256"] or sha256(vocabulary) != SYNONYMS_SHA:
        raise ValueError("CHAIR evaluator source or vocabulary changed.")
    for package in ("nltk", "inflect"):
        if version(package) != config[package]:
            raise ValueError(f"CHAIR requires {package}=={config[package]}.")
    import inflect
    import json
    import nltk
    import os
    from tqdm import tqdm

    nltk.data.path.insert(0, str(path.parent))
    tokenizer = path.parent / "tokenizers/punkt_tab/english"
    tokenizer_hashes = {file.name: sha256(file) for file in sorted(tokenizer.iterdir())}
    tokenizer_files = {"abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt"}
    if set(tokenizer_hashes) != tokenizer_files or Path(str(nltk.data.find("tokenizers/punkt_tab/english/"))) != tokenizer:
        raise ValueError("The packaged REVIS tokenizer data is unavailable.")

    # Execute the pinned class and its singularizer without the unused BLEU/COCOEvalCap imports.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in {"CHAIR", "singularize"}]
    env = {"nltk": nltk, "json": json, "os": os, "tqdm": tqdm,
           "_chair_inflect_engine": inflect.engine(), "DEFAULT_SYNONYMS_FILE": str(vocabulary)}
    exec(compile(tree, str(path), "exec"), env)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(annotations_file) as archive:
        for member in (f"annotations/{kind}_{split}2014.json" for kind in ("instances", "captions")
                       for split in ("train", "val")):
            target = annotations_dir / Path(member).name
            data = archive.read(member)
            if not target.exists() or target.read_bytes() != data:
                with target.open("wb") as handle:
                    handle.write(data)
        _, categories, _, present, _ = coco_index(archive, "val2014")
    evaluator = env["CHAIR"](ids, str(annotations_dir), str(vocabulary))
    evaluator.get_annotations()
    # The pinned scorer only reads the parsed word lists, including for repeated captions across methods.
    evaluator.caption_to_words = lru_cache(maxsize=8192)(evaluator.caption_to_words)
    names = {code: evaluator.inverse_synonym_dict[name] for code, name in categories.items()}
    truth = {key: {names[code] for code in present.get(key, set())} for key in ids}
    provenance = {**config, "annotations_archive_sha256": sha256(annotations_file),
                  "synonyms_sha256": SYNONYMS_SHA, "punkt_tab_sha256": tokenizer_hashes}
    return evaluator, truth, provenance


def caption_result(rows, reference, evaluator, truth, *, events=None):
    terms = {key: [] for key in ("CHAIRi", "CHAIRs", "object_recall", "mean_words")}
    entries = []
    lengths, repeated = [], []
    empty = zero_mentions = better = worse = original_true = 0
    original_hallucinated = corrected = corrupted = 0
    for row in rows:
        image = row["image_id"]
        caption = row.get("answer", "") if row["status"] == "ok" else ""
        words = WORD.findall(caption.casefold())
        trigrams = list(zip(words, words[1:], words[2:]))
        repeated.append(len(trigrams) - len(set(trigrams)))
        lengths.append(len(trigrams))
        empty += not caption.strip()
        _, objects = evaluator.caption_to_words(caption)
        zero_mentions += not objects
        invalid = sum(name not in evaluator.imid_to_objects[image] for name in objects)
        annotated = truth[image]
        matched = len(set(objects) & annotated)
        original = reference[row["id"]]
        old_text = original.get("answer", "") if original["status"] == "ok" else ""
        original_objects = evaluator.caption_to_words(old_text)[1]
        old = len(set(original_objects) & annotated)
        was_hallucinated = any(name not in evaluator.imid_to_objects[image] for name in original_objects)
        original_hallucinated += was_hallucinated
        if row["status"] == "ok":
            corrected += was_hallucinated and invalid == 0 and bool(objects)
            corrupted += not was_hallucinated and invalid > 0
            if events is not None and (was_hallucinated and invalid == 0 and objects
                                       or not was_hallucinated and invalid > 0):
                labels = evaluator.imid_to_objects[image]
                events.append({"id": row["id"], "image_id": image,
                               "change": "corrected" if was_hallucinated else "introduced",
                               "before": old_text, "after": caption,
                               "invalid_before": sorted(set(original_objects) - set(labels)),
                               "invalid_after": sorted(set(objects) - set(labels)),
                               "prefill_write": bool(row["trace"][0]["actual_trigger"])})
        original_true += old
        better += matched > old
        worse += matched < old
        terms["CHAIRi"].append((invalid, len(objects)))
        terms["CHAIRs"].append((int(invalid > 0), 1))
        terms["object_recall"].append((matched, len(annotated)))
        terms["mean_words"].append((len(words), 1))
        entries.append({"image_id": image, "caption": caption})
    totals = {name: tuple(map(sum, zip(*values))) for name, values in terms.items()}
    values = {key: ratio(*counts) for key, counts in totals.items()}
    authoritative = evaluator.compute_chair(entries)
    if any(abs((values[name] or 0) - authoritative[name]) > 1e-12 for name in ("CHAIRi", "CHAIRs")):
        raise RuntimeError("Per-image bootstrap contributions disagree with the upstream CHAIR evaluator.")
    values.update(
        expected=len(rows), generated=sum(row["status"] == "ok" for row in rows), empty=empty,
        zero_object_mentions=zero_mentions, object_mentions=totals["CHAIRi"][1],
        hallucinated_mentions=totals["CHAIRi"][0], hallucinated_captions=totals["CHAIRs"][0],
        mentioned_true_categories=totals["object_recall"][0], annotated_categories=totals["object_recall"][1],
        paired_object_recall_change=ratio(totals["object_recall"][0] - original_true, totals["object_recall"][1]),
        images_with_higher_recall=better, images_with_lower_recall=worse,
        mean_object_mentions=ratio(totals["CHAIRi"][1], len(rows)),
        corrected_hallucinated_captions=corrected, newly_hallucinated_captions=corrupted,
        original_hallucinated_captions=original_hallucinated,
        correction_rate=ratio(corrected, original_hallucinated),
        corruption_rate=ratio(corrupted, len(rows) - original_hallucinated),
        repeated_trigram_fraction=ratio(sum(repeated), sum(lengths)),
        mean_generated_tokens=mean([len(row["generated_token_ids"]) for row in rows if "generated_token_ids" in row]),
    )
    return values, [row["image_id"] for row in rows], terms


def verified_rows(path, manifest, qa):
    rows = read_jsonl(path)
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows) or set(index) != {sample["id"] for sample in manifest}:
        raise ValueError(f"Result coverage or uniqueness does not match the frozen manifest: {path}")
    ordered = []
    for sample in manifest:
        row = index[sample["id"]]
        if any(row.get(key) != value for key, value in sample.items()):
            raise ValueError(f"Result metadata differs from frozen sample {sample['id']} in {path}.")
        ordered.append(parsed(row) if qa else row)
    return ordered


def results_in(roots, suite, manifest):
    outputs = {}
    for root in roots:
        directory = root / suite
        paths = sorted(directory.glob("*/results.jsonl"))
        if not paths:
            continue
        if read_jsonl(directory / "manifest.jsonl") != manifest:
            raise ValueError(f"Run manifest disagrees with frozen {suite} inputs in {root}.")
        for path in paths:
            name = path.parent.name
            if name in outputs:
                raise ValueError(f"Duplicate source of {suite}/{name}.")
            outputs[name] = (path, verified_rows(path, manifest, suite != "chair"))
    return outputs


def audit_group(method, rows, originals):
    keys = ("prompt_ids_sha256", "pixel_tensor_sha256", "visual_prefix_sha256")
    comparable = ("baseline", "revis-formula", "revis-repo", "vcd-greedy", "unprotected-min", "image-protected", "mismatch-protected",
                  "random-protected", "image-strict", "affine-fixed", "image-r4", "image-r16", "image-uncentered",
                  "chair-64-baseline", "chair-64-image-protected", "chair-256-baseline", "chair-256-image-protected")
    for row in rows:
        before = originals[row["id"]]
        if (method in comparable and row["status"] == before["status"] == "ok"
                and any(row.get(key) != before.get(key) for key in keys)):
            raise ValueError(f"Controlled methods must see the same input: {method}/{row['id']}.")
        for step in row.get("trace", ()):
            check = step.get("writeback", {})
            if check and step["actual_trigger"] and (
                not check["finite"] or not check["total_budget_met"] or not check["visual_budget_met"]
                or (method.startswith("image-") or method in {"unprotected-min", "mismatch-protected", "random-protected"}
                    or method.endswith("-image-protected")) and not check["boundary_met"]
            ):
                raise ValueError(f"Accepted writeback violated policy: {method}/{row['id']}.")


def score_suite(suite, results, bootstrap, chair=None):
    if "baseline" not in results:
        raise ValueError(f"{suite} is missing the same-protocol original model.")
    base = {row["id"]: row for row in results["baseline"][1]}
    methods, cluster_tables = {}, {}
    events = []
    for method, (path, rows) in results.items():
        audit_group(method, rows, base)
        if suite == "chair":
            reference_name = method.rsplit("-", 2)[0] + "-baseline" if method.startswith("chair-") and method.endswith("image-protected") else "baseline"
            reference = {row["id"]: row for row in results[reference_name][1]}
            values, clusters, terms = caption_result(rows, reference, *chair,
                                                     events=events if method == "image-protected" else None)
        elif suite == "pairs":
            values, clusters, terms = pair_result(rows, base)
        else:
            values, clusters, terms = qa_result(rows, base)
        methods[method] = {
            "metrics": values, "trace": trigger_result(rows), "file": str(path), "sha256": sha256(path),
            "statuses": dict(Counter(row["status"] for row in rows)),
        }
        cluster_tables[method] = (clusters, terms)
    intervals = {}
    for method, (clusters, terms) in cluster_tables.items():
        if method.startswith("chair-"):
            names = ("-".join(method.split("-")[:2]) + "-baseline",)
        else:
            names = ("baseline", "revis-formula")
            if method == "image-protected" and suite in {"chair", "pairs", "adversarial"}:
                names += ("unprotected-min", "mismatch-protected", "random-protected", "image-strict", "affine-fixed")
        for name in names:
            if name == method or name not in cluster_tables:
                continue
            other_clusters, other_terms = cluster_tables[name]
            if other_clusters != clusters:
                raise ValueError(f"Paired cluster assignment changed in {suite}/{method}.")
            intervals[f"{method} - {name}"] = paired_intervals(clusters, terms, other_terms, **bootstrap)
    return {"methods": methods, "paired_intervals": intervals,
            **({"image_protected_caption_events": events} if suite == "chair" else {})}


def score_hulluedit(root, manifest, bootstrap):
    protocol = load_json(root / "protocol.json")
    if protocol["native_smoke"]:
        raise ValueError("The HulluEdit native smoke cannot enter the formal comparison.")
    methods, comparisons = {}, {}
    for name in ("native-llava-original", "hulluedit-repo"):
        path = root / name / "results.jsonl"
        records = read_jsonl(path)
        if len(records) != len(manifest):
            raise ValueError(f"Incomplete HulluEdit comparison: {name}.")
        rows = []
        for record, row in zip(records, manifest):
            expected = {"question_id": row["question_id"], "image": row["image"].removeprefix("val2014/"),
                        "text": row["text"], "label": row["label"]}
            if record["input"] != expected or record["status"] == "ok" and record["image_sha256"] != row["image_sha256"]:
                raise ValueError(f"HulluEdit input differs from frozen Adversarial example {row['id']}.")
            rows.append(parsed({**row, "status": record["status"], "answer": record.get("answer", "")}))
        if name == "native-llava-original":
            reference = {row["id"]: row for row in rows}
        scores, clusters, terms = qa_result(rows, reference)
        methods[name] = {"metrics": scores, "result_sha256": sha256(path), "path": str(path)}
        comparisons[name] = (clusters, terms)
    clusters, candidate = comparisons["hulluedit-repo"]
    _, baseline = comparisons["native-llava-original"]
    return {"protocol": protocol, "methods": methods,
            "paired_intervals": paired_intervals(clusters, candidate, baseline, **bootstrap)}


def write_tables(run, report):
    records = []
    for suite, result in report["suites"].items():
        for method, contents in result["methods"].items():
            counts = contents["statuses"]
            generated, expected = counts.get("ok", 0), sum(counts.values())
            records.append({**contents["metrics"], "suite": suite, "method": method,
                            "expected": expected, "generated": generated, "coverage": generated / expected,
                            "failure_rate": (expected - generated) / expected})
    ablations = [row for row in records if row["method"] in ABLATION_NAMES or row["method"].startswith("chair-")]
    main = [row for row in records if row not in ablations]
    anchors = {"baseline", "image-protected", "unprotected-min"}
    control_rows = [row for row in main if row["method"] in anchors
                    and any(extra["suite"] == row["suite"] for extra in ablations)]
    tables = {"formal-table.csv": records, "formal-main.csv": main, "formal-ablations.csv": control_rows + ablations}
    if "native_hulluedit" in report:
        tables["formal-native-hulluedit.csv"] = [
            {**row["metrics"], "suite": "adversarial", "method": name, "failure_rate": 1 - row["metrics"]["coverage"]}
            for name, row in report["native_hulluedit"]["methods"].items()
        ]
    for file, group in tables.items():
        with (run / file).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, TABLE_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--extra-run-dir", action="append", default=[], type=Path)
    parser.add_argument("--hulluedit-run-dir", type=Path)
    parser.add_argument("--revis-dir", required=True, type=Path)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    args = parser.parse_args()
    config, frozen = load_json(PROTOCOL), load_json(FROZEN)
    source, stage5, run = args.stage2_dir.resolve(), args.stage5_dir.resolve(), args.run_dir.resolve()
    inputs, inventory, _, _ = stage2_artifacts(source)
    data = check_formal(source, stage5, inventory, frozen, load_json(CONFIG), CONFIG)
    report = {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
              "freeze_sha256": sha256(FROZEN), "config_sha256": sha256(PROTOCOL), "model": inputs["model"],
              "bootstrap": config["bootstrap"], "suites": {}}
    for suite in args.suites:
        _, manifest_path, _, manifest = data[suite]
        results = results_in((run, *(path.resolve() for path in args.extra_run_dir)), suite, manifest)
        if not results:
            raise ValueError(f"No complete result files for requested suite {suite}.")
        chair = None
        if suite == "chair":
            evaluator, truth, report["chair_provenance"] = chair_evaluator(
                args.revis_dir.resolve(), Path(inputs["annotations"]), run / "score-inputs/annotations",
                [row["image_id"] for row in manifest], config["chair"],
            )
            chair = (evaluator, truth)
        report["suites"][suite] = {"manifest_sha256": sha256(manifest_path),
                                   "manifest_path": str(manifest_path),
                                   **score_suite(suite, results, config["bootstrap"], chair)}
        print(f"{suite}: scored {len(results)} methods on {len(manifest)} frozen rows", flush=True)
    if args.hulluedit_run_dir is not None:
        report["native_hulluedit"] = score_hulluedit(args.hulluedit_run_dir.resolve(), data["adversarial"][-1], config["bootstrap"])
    save_json(run / "formal-scores.json", report)
    write_tables(run, report)


if __name__ == "__main__":
    main()
