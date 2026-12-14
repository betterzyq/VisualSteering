"""Run the prespecified mechanism ablations, length checks, and MME controls."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path
import platform

import torch

from check_stage0 import git, sha256
from run_stage2 import execute_case, read_tensor, save_tensor
from stage1_data import jsonl, load_json, read_jsonl, save_json
from stage4_llava import mismatch_map
from stage5_data import CONFIG, retain, run_group, stage2_artifacts
from stage5_engine import DevelopmentEngine, model_sample
from stage5_formal import check_formal
from stage6_score import FROZEN, PROTOCOL


ABLATIONS = {
    "affine-fixed": {"method": "affine-fixed"},
    "image-strict": {"method": "image-strict", "epsilon_ratio": 0.0},
    "image-r4": {"method": "image-strict", "rank": 4},
    "image-r16": {"method": "image-strict", "rank": 16},
    "image-uncentered": {"method": "image-strict", "center": False},
}
LENGTH_CONTROLS = {
    f"chair-{tokens}-{method}": {"method": hook, "caption_max_new_tokens": tokens}
    for tokens in (64, 256) for method, hook in (("baseline", "baseline"), ("image-protected", "image-strict"))
}
MME_METHODS = {"baseline": {"method": "baseline"}, "image-protected": {"method": "image-strict"},
               "revis-formula": {"method": "revis-formula"}}


def verified_study(source, stage5):
    inputs, inventory, thresholds, directions = stage2_artifacts(source)
    config, frozen = load_json(CONFIG), load_json(FROZEN)
    data = check_formal(source, stage5, inventory, frozen, config, CONFIG)
    gate = read_tensor(stage5 / "gate.pt")
    if not (thresholds["selected_layer"] == frozen["layer"] and gate["theta"] == frozen["theta"]
            and thresholds["revis"]["tau"] == frozen["revis_tau"]):
        raise ValueError("Frozen layer or threshold disagrees with the calibrated artifact.")
    return inputs, thresholds, directions, config, frozen, data, gate


def signature(inputs, config, frozen, data_path):
    return {
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "freeze_sha256": sha256(FROZEN), "stage6_config_sha256": sha256(PROTOCOL),
        "manifest_sha256": sha256(data_path), "model": inputs["model"], "processor": inputs["llava_model_config"],
        "upstreams": inputs["upstreams"], "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": version("transformers"), "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
        "decoding": {"greedy": True, "batch_size": 1, "qa_max_new_tokens": config["qa_max_new_tokens"],
                     "caption_max_new_tokens": config["caption_max_new_tokens"]},
        "seed": config["seed"], "decoder_block_zero_based": frozen["layer"],
    }


def cache_original_bases(engine, root, inventory, rows):
    first = {}
    for row in rows:
        first.setdefault(row["image"], row)
    path = engine.directory / "basis-prefill.jsonl"
    if path.is_file():
        observations = read_jsonl(path)
        for row in observations:
            engine.current_basis(first[row["image"]], row)
    else:
        observations = []
        for i, row in enumerate(first.values(), 1):
            def prefill(sample, image):
                output, _, _ = engine.generate(model_sample(sample), image, "baseline", max_tokens=1)
                return output

            record = execute_case(root, inventory, row, prefill)
            if record["status"] != "ok":
                save_json(engine.directory / "basis-failed.json", record)
                raise RuntimeError(f"Basis computation failed on {record['id']}: {record['error']}")
            observations.append(record)
            if i % 50 == 0 or i == len(first):
                print(f"{engine.directory.name} image bases: {i}/{len(first)}", flush=True)
        retain(path, jsonl(observations))
    if set(engine.bases) != set(first):
        raise ValueError("Incomplete cache of original image states.")


def seed_chair_lengths(engine, root, inventory, rows, directory, method, parameters, sources, reference_limit):
    if not method.startswith("chair-"):
        return
    limit = parameters["caption_max_new_tokens"]
    hook = parameters["method"]
    original_name = "baseline" if hook == "baseline" else "image-protected"
    paths = [path.resolve() / "chair" / original_name / "results.jsonl" for path in sources]
    paths = [path for path in paths if path.is_file()]
    if len(paths) != 1:
        raise ValueError(f"Expected one complete {original_name} CHAIR source for changing the token cap.")
    original_file = paths[0]
    protocol = load_json(original_file.parents[1] / "protocol.json")
    freeze_hash = sha256(FROZEN)
    if protocol["freeze_sha256"] != freeze_hash:
        raise ValueError("Source captions were generated under another freeze.")
    decoder = engine.model.generation_config
    if decoder.forced_eos_token_id is not None or decoder.max_time is not None:
        raise ValueError("The model has a length-dependent stopping rule. Run the length groups independently.")
    eos_ids = {decoder.eos_token_id} if isinstance(decoder.eos_token_id, int) else set(decoder.eos_token_id or ())
    previous = read_jsonl(original_file)
    manifest = {row["id"]: row for row in rows}
    if len(previous) != len(manifest) or {row["id"] for row in previous} != set(manifest):
        raise ValueError("The source is missing locked CHAIR rows.")
    ready = []
    for old in previous:
        if old["status"] != "ok" or any(old.get(key) != value for key, value in manifest[old["id"]].items()):
            raise ValueError(f"Source caption does not match its frozen image: {old['id']}.")
        tokens = old["generated_token_ids"]
        if not tokens or len(tokens) > reference_limit or not old.get("prompt_ids_sha256"):
            raise ValueError(f"Unexpected source caption length or metadata: {old['id']}.")
        if len(tokens) < limit and tokens[-1] not in eos_ids:
            continue
        stop = min(len(tokens), limit)
        ready.append({**{key: value for key, value in old.items() if key != "generation_seconds"},
                      "answer": engine.processor.decode(tokens[:stop], skip_special_tokens=True).strip(),
                      "generated_token_ids": tokens[:stop], "trace": old["trace"][:stop],
                      "length_reused_from": {"token_limit": reference_limit, "freeze_sha256": freeze_hash}})
    if not ready:
        return
    proof_path = directory / "length-reuse.json"
    digested = sha256(original_file)
    proof_size = min(8, len(ready))
    checked = [ready[i * len(ready) // proof_size]["id"] for i in range(proof_size)]
    proof = {"source_results_sha256": digested, "audit_sample_ids": checked, "eligible": len(ready),
             "shorter_limit": min(limit, reference_limit), "longer_limit": max(limit, reference_limit)}
    if proof_path.is_file():
        if load_json(proof_path) != proof:
            raise ValueError("The saved caption reuse proof differs from the current input.")
    else:
        selected = set(checked)
        for projected in ready:
            if projected["id"] not in selected:
                continue

            def generate(row, image):
                output, _ = engine.run_sample(row, image, hook)
                return output

            actual = execute_case(root, inventory, manifest[projected["id"]], generate)
            if actual["status"] != "ok" or any(actual[key] != projected[key] for key in (
                "generated_token_ids", "trace", "answer", "prompt_ids_sha256", "pixel_tensor_sha256", "visual_prefix_sha256",
            )):
                raise RuntimeError(f"Caption token-cap reuse failed its independent GPU check: {projected['id']}.")
        save_json(proof_path, proof)
    for row in ready:
        path = directory / "cases" / (row["id"].replace(":", "-") + ".pt")
        if not path.exists():
            save_tensor(path, row)
    print(f"{method}: validated reuse for {len(ready)}/{len(rows)} captions", flush=True)


def run_extensions(args, study, suite_data, definitions):
    inputs, thresholds, directions, config, frozen, _, gate = study
    root, path, inventory, rows = suite_data
    output = args.run_dir.resolve() / args.suite
    output.mkdir(parents=True, exist_ok=True)
    config = {**config, "caption_max_new_tokens": frozen["formal_chair_max_new_tokens"]}
    retain(output / "manifest.jsonl", jsonl(rows))
    retain(output / "protocol.json", jsonl([signature(inputs, config, frozen, path)]))
    mapping = mismatch_map((row["image"] for row in rows), config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = None
    for method, parameters in definitions.items():
        if args.methods and method not in args.methods:
            continue
        directory = output / method
        status = directory / "coverage.json"
        if status.is_file() and load_json(status)["counts"] == {"ok": len(rows)} and (directory / "results.jsonl").is_file():
            continue
        if args.core_run_dir is not None and args.suite != "mme":
            cache = args.core_run_dir.resolve() / args.suite
            if not (cache / "basis-prefill.jsonl").is_file():
                raise ValueError(f"The approved core basis cache is missing for {args.suite}.")
        else:
            cache = output
        if not parameters.get("center", True):
            cache = output / "uncentered"
        method_config = {**config, "center": parameters.get("center", True),
                         "caption_max_new_tokens": parameters.get("caption_max_new_tokens", config["caption_max_new_tokens"])}
        if engine is None or engine.directory != cache:
            if engine is not None:
                del engine
                torch.cuda.empty_cache()
            engine = DevelopmentEngine(inputs, thresholds, directions, method_config, cache, mapping)
            engine.set_gate(gate)
            cache_original_bases(engine, root, inventory, rows)
        engine.config = method_config
        engine.profile = {key: parameters.get(key, value) for key, value in frozen["profile"].items()}
        retain(directory / "effective.json", jsonl([{
            "method": method, "hook": parameters["method"], "profile": engine.profile,
            "centered": method_config["center"], "max_new_tokens": method_config[f"{rows[0]['task']}_max_new_tokens"],
            "cached_basis_prefill_sha256": sha256(cache / "basis-prefill.jsonl"),
        }]))
        if args.reuse_chair_from:
            seed_chair_lengths(engine, root, inventory, rows, directory, method, parameters,
                               args.reuse_chair_from, frozen["formal_chair_max_new_tokens"])
        torch.cuda.reset_peak_memory_stats()
        result = run_group(engine, root, rows, inventory, directory, parameters["method"], retry=args.retry_failures)
        counts = dict(Counter(row["status"] for row in result))
        save_json(status, {"expected": len(rows), "counts": counts, "peak_bytes": torch.cuda.max_memory_allocated()})
        if counts != {"ok": len(rows)}:
            raise RuntimeError(f"Incomplete group for {args.suite}/{method}: {counts}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--core-run-dir", type=Path)
    parser.add_argument("--suite", required=True, choices=("chair", "adversarial", "pairs", "mme"))
    parser.add_argument("--mme-dir", type=Path)
    parser.add_argument("--reuse-chair-from", type=Path, action="append", default=[])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    source, stage5 = args.stage2_dir.resolve(), args.stage5_dir.resolve()
    study = verified_study(source, stage5)
    if args.suite == "mme":
        if args.mme_dir is None:
            parser.error("--mme-dir is required for MME.")
        from stage6_mme import mme_inputs
        suite_data, definitions = mme_inputs(args.mme_dir.resolve()), MME_METHODS
        # MME questions already carry the official yes/no suffix.
        inputs, thresholds, directions, config, frozen, data, gate = study
        study = inputs, thresholds, directions, {**config, "question_suffix": ""}, frozen, data, gate
    else:
        suite_data = study[5][args.suite]
        definitions = ABLATIONS | LENGTH_CONTROLS if args.suite == "chair" else ABLATIONS
    if args.methods and set(args.methods) - definitions.keys():
        parser.error(f"Available methods for {args.suite}: {', '.join(definitions)}")
    lock_dir = args.run_dir.resolve() / args.suite
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_extensions(args, study, suite_data, definitions)


if __name__ == "__main__":
    main()
