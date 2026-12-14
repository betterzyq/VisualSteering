"""Run the shared Stage 1 POPE protocol with frozen inputs and resumable outputs."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path
import platform
import re
import sys

import torch

from check_stage0 import git
from stage1_audit import capture_timing
from stage1_data import SUBSETS, atomic_write, jsonl, load_inputs, load_json, read_image, save_json
from stage1_llava import LlavaSmoke


METHODS = ("baseline", "revis-repo", "revis-formula")
ANSWER = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def parse_answer(text):
    match = ANSWER.search(text)
    return match.group().lower() if match else "unknown"


def metrics(rows):
    counts = Counter(
        (row["label"], row["prediction"] if row["status"] == "ok" else "failed") for row in rows
    )
    tp = counts["yes", "yes"]
    tn = counts["no", "no"]
    fp = counts["no", "yes"]
    fn = counts["yes", "no"]
    yes_total = sum(count for (label, _), count in counts.items() if label == "yes")
    no_total = len(rows) - yes_total
    unknown_yes, unknown_no = counts["yes", "unknown"], counts["no", "unknown"]
    failed_yes, failed_no = counts["yes", "failed"], counts["no", "failed"]

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "expected": len(rows),
        "generated": len(rows) - failed_yes - failed_no,
        "coverage": ratio(len(rows) - failed_yes - failed_no, len(rows)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "unknown_yes": unknown_yes, "unknown_no": unknown_no,
        "unparseable": unknown_yes + unknown_no,
        "failed_yes": failed_yes, "failed_no": failed_no,
        "failures": dict(Counter(row["status"] for row in rows if row["status"] != "ok")),
        "accuracy": ratio(tp + tn, len(rows)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, yes_total),
        "f1": ratio(2 * tp, tp + fp + yes_total),
        "fpr": ratio(fp, no_total),
        "yes_ratio": ratio(tp + fp, len(rows)),
    }


def evaluate(model, inputs, sample, method):
    failure = None
    try:
        image = read_image(inputs, sample)
    except FileNotFoundError as error:
        failure = ("missing_image", error)
    except OSError as error:
        failure = ("image_decode_error", error)
    except ValueError as error:
        failure = ("input_error", error)
    else:
        try:
            output, _ = model.generate(model.prepare(image, sample["text"]), method)
        except torch.cuda.OutOfMemoryError as error:
            failure = ("cuda_oom", error)
        except Exception as error:
            failure = ("inference_error", error)
        else:
            return {**sample, **output, "status": "ok", "prediction": parse_answer(output["answer"])}

    status, error = failure
    return {
        **sample, "status": status, "prediction": None,
        "error": {"type": type(error).__name__, "message": str(error)},
    }


def run_questions(model, inputs, manifest, directory, method, retry_failures):
    rows = []
    for index, sample in enumerate(manifest, 1):
        case = directory / "samples" / (sample["id"].replace(":", "-") + ".json")
        record = load_json(case) if case.is_file() else None
        if record is not None and any(record[key] != value for key, value in sample.items()):
            raise ValueError(f"Checkpointed result does not match input {sample['id']}.")
        if record is None or (retry_failures and record["status"] != "ok"):
            record = evaluate(model, inputs, sample, method)
            save_json(case, record)
            if record["status"] != "ok":
                print(f"{method} {sample['id']}: {record['status']} {record['error']['message']}")
        rows.append(record)
        if index % 20 == 0 or index == len(manifest):
            print(f"{method}: {index}/{len(manifest)}")

    atomic_write(directory / "results.jsonl", jsonl(rows))
    atomic_write(directory / "failures.jsonl", jsonl(row for row in rows if row["status"] != "ok"))
    return {
        "overall": metrics(rows),
        "subsets": {subset: metrics([row for row in rows if row["subset"] == subset]) for subset in SUBSETS},
        "decoder_calls": sum(len(row.get("trace", ())) for row in rows),
        "samples_triggered": sum(
            any(step["gated_positions"] > 0 for step in row.get("trace", ())) for row in rows
        ),
        "samples_changed": sum(
            any(step["changed_positions"] > 0 for step in row.get("trace", ())) for row in rows
        ),
    }


def run_method(model, inputs, manifest, args, method, metadata):
    directory = args.run_dir / method
    directory.mkdir(exist_ok=True)
    run_info = {**metadata, "method": method}
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info_path = directory / "run.json"
        if info_path.exists():
            old_info = load_json(info_path)
            if old_info["signature"] != run_info:
                raise ValueError(f"Cannot resume {method}: the saved runtime or input signature differs.")
            complete = (directory / "summary.json").is_file() and (
                method == "audit" or all(
                    (directory / name).is_file() for name in ("results.jsonl", "failures.jsonl")
                )
            )
            if old_info["status"] == "passed" and complete:
                print(f"{method}: complete, reusing saved outputs")
                return
        report = {"signature": run_info, "status": "running", "launcher": sys.argv}
        save_json(info_path, report)
        summary = {}
        torch.cuda.reset_peak_memory_stats()
        try:
            if method == "audit":
                capture_timing(model, inputs, manifest, summary)
            else:
                summary = run_questions(model, inputs, manifest, directory, method, args.retry_failures)
                if summary["overall"]["coverage"] != 1.0:
                    raise RuntimeError(f"{method} had incomplete generation coverage.")
            report["status"] = "passed"
        except Exception as error:
            report["status"] = "failed"
            report["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            save_json(directory / "summary.json", summary)
            save_json(info_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--revis-dir", required=True, type=Path)
    parser.add_argument("--method", choices=(*METHODS, "audit"), nargs="+", default=[*METHODS, "audit"])
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    inputs, manifest = load_inputs(args.run_dir)
    torch.manual_seed(inputs["config"]["seed"])
    model = LlavaSmoke(inputs, args.revis_dir.resolve())
    runtime = model.runtime_info()
    print(f"{runtime['layer']['decoder_path']} -> REVIS vector key {runtime['layer']['vector_key']}")
    metadata = {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("torch", "torchvision", "transformers", "tokenizers",
                                              "accelerate", "Pillow", "safetensors", "huggingface-hub")
        },
        "config": inputs["config"],
        "config_sha256": inputs["config_sha256"],
        "manifest_sha256": inputs["manifest_sha256"],
        "model": inputs["model"],
        "model_dir": inputs["model_dir"],
        "upstreams": inputs["upstreams"],
        "runtime": runtime,
        "answer_parser": "First standalone yes/no (case insensitive). Unknown if none.",
    }
    for method in args.method:
        run_method(model, inputs, manifest, args, method, metadata)


if __name__ == "__main__":
    main()
