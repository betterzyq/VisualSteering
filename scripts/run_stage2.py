"""Resumable GPU extraction, calibration, and independent development diagnosis."""

import argparse
import fcntl
from importlib.metadata import version
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile

from PIL import Image
import torch

from check_stage0 import git, sha256
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json
from stage2_llava import ActivationReader
from stage2_stats import choose_layer, fit_direction, layer_diagnostics, score_cases


PHASES = ("extract", "calibrate", "develop")


def load_inputs(directory):
    inputs = load_json(directory / "inputs.json")
    for name, expected in inputs["manifests"].items():
        if sha256(directory / "manifests" / name) != expected:
            raise ValueError(f"Frozen manifest changed: {name}")
    if sha256(directory / "images.json") != inputs["image_inventory_sha256"]:
        raise ValueError("Frozen image inventory changed.")
    model = Path(inputs["model_dir"])
    for name, expected in inputs["model_shard_stats"].items():
        stat = (model / name).stat()
        if (stat.st_size, stat.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
            raise ValueError(f"Model shard changed: {name}")
    for name, expected in inputs["model_assets"].items():
        if sha256(model / name) != expected:
            raise ValueError(f"Model config or processor asset changed: {name}")
    return inputs


def save_tensor(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(data, handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_tensor(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def execute_case(root, inventory, sample, operation):
    path = root / "images" / sample["image"]
    try:
        if sha256(path) != inventory[sample["image"]]["sha256"]:
            raise ValueError("Image bytes do not match the frozen inventory.")
        with Image.open(path) as file:
            image = file.convert("RGB")
    except FileNotFoundError as error:
        status, failure = "missing_image", error
    except OSError as error:
        status, failure = "image_decode_error", error
    except ValueError as error:
        status, failure = "input_error", error
    else:
        try:
            observed = operation(sample, image)
        except torch.cuda.OutOfMemoryError as error:
            status, failure = "cuda_oom", error
        except Exception as error:
            status, failure = "inference_error", error
        else:
            return {**sample, **observed, "status": "ok"}
    return {**sample, "status": status, "error": {"type": type(failure).__name__, "message": str(failure)}}


def collect(root, name, rows, inventory, operation, retry_failures):
    cases = []
    for index, sample in enumerate(rows, 1):
        file = root / "cases" / name / (sample["id"].replace(":", "-") + ".pt")
        case = read_tensor(file) if file.is_file() else None
        if case is not None and any(case[k] != v for k, v in sample.items()):
            raise ValueError(f"Checkpointed {name} case differs from the manifest: {sample['id']}")
        if case is None or (retry_failures and case["status"] != "ok"):
            case = execute_case(root, inventory, sample, operation)
            save_tensor(file, case)
            if case["status"] != "ok":
                print(f"{sample['id']}: {case['status']} {case['error']['message']}", flush=True)
        cases.append(case)
        if index % 50 == 0 or index == len(rows):
            print(f"{name}: {index}/{len(rows)}", flush=True)
    return cases


def extract(root, model, inputs, inventory, retry_failures):
    manifest = read_jsonl(root / "manifests/extraction.jsonl")
    cases = collect(root, "extraction", manifest, inventory, model.extract, retry_failures)
    failures = [{"id": case["id"], "status": case["status"], "error": case["error"]}
                for case in cases if case["status"] != "ok"]
    atomic_write(root / "extraction-failures.jsonl", jsonl(failures))
    direction, layers = fit_direction(cases)
    direction_path = root / "directions.pt"
    fingerprint = {
        "manifest_sha256": inputs["manifests"]["extraction.jsonl"],
        "config_sha256": inputs["config_sha256"],
        "model_revision": inputs["model"]["revision"],
    }
    save_tensor(direction_path, {**direction, "fingerprint": fingerprint})
    sample = next(case for case in cases if case["status"] == "ok")
    report = {
        "expected": len(manifest),
        "successful": len(manifest) - len(failures),
        "failures": failures,
        "direction_sha256": sha256(direction_path),
        "layers": layers,
        "shape": list(direction["visual"].shape),
        "template_example": {"id": sample["id"], "conditions": sample["conditions"]},
        "max_orthogonality_abs_cosine": max(row["orthogonality_abs_cosine"] for row in layers),
        "fingerprint": fingerprint,
    }
    save_json(root / "extraction-summary.json", report)
    print(f"Extraction: {report['successful']}/{len(manifest)}, shape {report['shape']}, "
          f"maximum |cos(w, prior)|={report['max_orthogonality_abs_cosine']:.3g}", flush=True)
    print(f"Actual templates and token positions: {report['template_example']}", flush=True)


def load_direction(root):
    report = load_json(root / "extraction-summary.json")
    path = root / "directions.pt"
    if sha256(path) != report["direction_sha256"]:
        raise ValueError("The extracted directions changed.")
    return read_tensor(path), report["direction_sha256"]


def calibrate(root, model, inputs, inventory, retry_failures):
    direction, direction_sha = load_direction(root)
    config = inputs["config"]
    rows = read_jsonl(root / "manifests/calibration.jsonl")
    attempts = []
    for budget in config["splits"]["calibration_batches"]:
        subset = rows[:2 * budget]
        if len({row["image_id"] for row in subset}) != budget:
            raise ValueError("Cumulative calibration prefix is not the requested number of images.")
        cases = collect(root, "calibration", subset, inventory, model.answer, retry_failures)
        scored = score_cases(cases, direction)
        table = layer_diagnostics(scored, len(model.layers), config["calibration"])
        selection = choose_layer(table, config["calibration"]["min_false_positives"])
        table_path = root / f"calibration-{budget}.json"
        save_json(table_path, {**table, "selection": selection, "images": budget})
        attempts.append({
            "images": budget, "counts": table["counts"], **selection,
            "layer_table": table_path.name,
        })
        save_json(root / "calibration-attempts.json", attempts)
        print(f"Calibration at {budget} images: {attempts[-1]}", flush=True)
        if selection["selected_layer"] is not None:
            break
    atomic_write(root / "calibration-scores.jsonl", jsonl(scored))
    index = selection["selected_layer"]
    row = table["layers"][index] if index is not None else {}
    save_json(root / "thresholds.json", {
        **selection,
        "calibration_images": budget,
        "calibration_counts": table["counts"],
        "calibration_table": table_path.name,
        "model_id": inputs["model"]["id"],
        "model_revision": inputs["model"]["revision"],
        "config_sha256": inputs["config_sha256"],
        "calibration_manifest_sha256": inputs["manifests"]["calibration.jsonl"],
        "seed": config["seed"],
        "layer_numbering": "zero-based decoder block output",
        "direction_file": "directions.pt",
        "direction_sha256": direction_sha,
        "direction_index": index,
        "revis": {
            "direction_key": "visual",
            "risk": "-cos(h, v_visual)",
            "tau": row.get("revis_tau"),
            "factual_percentile": config["calibration"]["revis_factual_percentile"],
            "trigger": "risk > tau",
        },
        "affine": {
            "direction_key": "unit_visual",
            "score": "w_dot_h - theta",
            "theta": row.get("affine_theta"),
            "factual_percentile": config["calibration"]["affine_factual_percentile"],
            "trigger": "score < 0",
        },
    })
    return selection["status"]


def pair_summary(scored):
    pairs = {}
    for case in scored:
        pairs.setdefault(case["pair_id"], {})[case["label"]] = case.get("prediction")
    usable = [pair for pair in pairs.values() if set(pair.values()) <= {"yes", "no"} and len(pair) == 2]
    both = sum(pair["yes"] == "yes" and pair["no"] == "no" for pair in usable)
    flips = sum(pair["yes"] != pair["no"] for pair in usable)
    return {"pairs": len(pairs), "parseable_pairs": len(usable), "both_correct": both, "different_answers": flips}


def develop(root, model, inputs, inventory, retry_failures):
    direction, direction_sha = load_direction(root)
    boundary = load_json(root / "thresholds.json")
    if direction_sha != boundary["direction_sha256"]:
        raise ValueError("Calibration and development directions differ.")
    calibrated = load_json(root / boundary["calibration_table"])["layers"]
    config = inputs["config"]["calibration"]
    for group in ("development", "development-pairs"):
        rows = read_jsonl(root / f"manifests/{group}.jsonl")
        cases = collect(root, group, rows, inventory, model.answer, retry_failures)
        scored = score_cases(cases, direction)
        table = layer_diagnostics(scored, len(model.layers), config, fitted=calibrated)
        index = boundary["selected_layer"]
        selected = table["layers"][index] if index is not None else None
        report = {**table, "selected_layer": index, "selected_diagnostics": selected}
        if selected:
            report["gate_verdict_fp_vs_tn"] = {}
            for name in ("revis", "affine_negative_dot"):
                auc = selected[name]["fp_vs_tn"]["auroc"]
                verdict = "insufficient_cohorts" if auc is None else (
                    "weak_or_inverted" if auc <= config["weak_dev_auroc_limit"] else "above_weak_limit"
                )
                report["gate_verdict_fp_vs_tn"][name] = verdict
        if group == "development-pairs":
            report["pairs"] = pair_summary(scored)
        atomic_write(root / f"{group}-scores.jsonl", jsonl(scored))
        save_json(root / f"{group}-summary.json", report)
        print(f"{group}: {table['counts']}, selected layer {index}, "
              f"gate {report.get('gate_verdict_fp_vs_tn')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, nargs="+", default=list(PHASES))
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    root = args.run_dir
    inputs = load_inputs(root)
    inventory = load_json(root / "images.json")
    with (root / ".stage2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(inputs["config"]["seed"])
        torch.set_num_threads(4)
        model = ActivationReader(inputs)
        signature = {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
            "manifest_git_sha": inputs["git_sha"],
            "config_sha256": inputs["config_sha256"],
            "manifests": inputs["manifests"],
            "model": inputs["model"],
            "upstreams": inputs["upstreams"],
            "seed": inputs["config"]["seed"],
            "cpu_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "torch", "transformers", "accelerate", "tokenizers", "Pillow", "safetensors", "numpy"
            )},
            "runtime": model.metadata(),
        }
        path = root / "run.json"
        run = load_json(path) if path.is_file() else {"signature": signature, "phases": {}}
        if run["signature"] != signature:
            raise ValueError("Run signature changed. Resume from the original code and input data.")
        operations = {"extract": extract, "calibrate": calibrate, "develop": develop}
        for phase in args.phase:
            meta = {"status": "running", "command": sys.argv}
            run["phases"][phase] = meta
            save_json(path, run)
            torch.cuda.reset_peak_memory_stats()
            try:
                outcome = operations[phase](root, model, inputs, inventory, args.retry_failures)
                meta["status"] = "passed"
                if phase == "calibrate":
                    meta["selection_status"] = outcome
            except Exception as error:
                meta.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
                raise
            finally:
                meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                save_json(path, run)


if __name__ == "__main__":
    main()
