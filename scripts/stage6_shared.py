"""Evaluate core hooks together only while their actual FP16 writebacks agree."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import torch

from check_stage0 import sha256
from run_stage1 import parse_answer
from run_stage2 import execute_case, save_tensor
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json
from stage4_llava import mismatch_map
from stage5_data import read_case, retain
from stage5_engine import DevelopmentEngine
from stage5_formal import FORMAL_METHODS, SUITES
from stage6_extensions import ABLATIONS, cache_original_bases, signature, verified_study


CORE = ("baseline", "image-protected", "revis-formula", "unprotected-min", "mismatch-protected", "random-protected")
TRACE_FIELDS = ("call", "phase", "cache_class", "cache_positions", "hidden_shape", "dtype", "image_positions_changed")


class SharedEngine(DevelopmentEngine):
    def evaluate_state(self, h, sample, current, method, **kwargs):
        active_profile = self.profile
        written, step = super().evaluate_state(h, sample, current, method, **kwargs)
        differing = []
        try:
            for name, trace in self.equivalent.items():
                method_alias, self.profile = self.variants[name]
                other, recorded = super().evaluate_state(h, sample, current, method_alias, **kwargs)
                if written.dtype != torch.float16 or other.dtype != torch.float16:
                    raise RuntimeError("Equivalence is defined on the actual FP16 writeback.")
                if torch.equal(written.view(torch.int16), other.view(torch.int16)):
                    trace.append(recorded)
                else:
                    differing.append(name)
        finally:
            self.profile = active_profile
        for name in differing:
            self.equivalent.pop(name)
        return written, step

    def generate_equivalent(self, sample, image, names):
        primary = names[0]
        self.equivalent = {name: [] for name in names[1:]}
        method, self.profile = self.variants[primary]
        result, _ = self.run_sample(sample, image, method)
        if sample["task"] == "qa":
            result["prediction"] = parse_answer(result["answer"])
        output = {primary: result}
        fields = [{key: step[key] for key in TRACE_FIELDS} for step in result["trace"]]
        for name, steps in self.equivalent.items():
            if len(steps) != len(fields):
                raise RuntimeError("An equivalent generation is missing decoder observations.")
            output[name] = {
                **{key: value for key, value in result.items() if key not in {"trace", "generation_seconds"}},
                "trace": [{**a, **b} for a, b in zip(fields, steps)],
                "shared_decode_primary": primary,
            }
        return output


def seed_from_pope(run, suite, names, rows, study):
    if suite not in ("random", "popular"):
        return
    datasets = study[5]
    for previous in ("adversarial", "random"):
        if previous == suite:
            break
        if not (run / previous / "manifest.jsonl").is_file():
            continue
        inputs, _, _, config, frozen, _, _ = study
        prior = datasets[previous]
        if load_json(run / previous / "protocol.json") != signature(inputs, config, frozen, prior[1]):
            raise ValueError(f"Original protocol for {previous} differs.")
        before = {row["image"]: (row["text"], row["image_sha256"]) for row in reversed(prior[-1])}
        if before != {row["image"]: (row["text"], row["image_sha256"]) for row in reversed(rows)}:
            raise ValueError("The POPE suites do not have identical basis-source prompts.")
        for name in names:
            path = run / previous / name / "results.jsonl"
            if not path.is_file():
                continue
            records = read_jsonl(path)
            if len(records) != len(prior[-1]) or any(
                any(record.get(key) != value for key, value in expected.items())
                for record, expected in zip(records, prior[-1])
            ):
                raise ValueError(f"Cannot reuse mismatched results in {path}.")
            available = {(row["image_sha256"], row["text"], row["label"]): row for row in records if row["status"] == "ok"}
            for row in rows:
                cached = case_path(run / suite, name, row)
                record = available.get((row["image_sha256"], row["text"], row["label"]))
                if record is not None and not cached.is_file():
                    save_tensor(cached, {**record, **row, "reused_from": {"suite": previous, "id": record["id"]}})


def case_path(directory, method, row):
    return directory / method / "cases" / (row["id"].replace(":", "-") + ".pt")


def run_shared(args, suite, study):
    inputs, thresholds, directions, config, frozen, data, gate = study
    root, manifest, inventory, rows = data[suite]
    directory = args.run_dir.resolve() / suite
    directory.mkdir(parents=True, exist_ok=True)
    names = list(args.methods or CORE)
    config = {**config, "caption_max_new_tokens": frozen["formal_chair_max_new_tokens"]}
    if args.smoke:
        rows = rows[:8]
    settings = {**signature(inputs, config, frozen, manifest), **({"smoke": True} if args.smoke else {})}
    retain(directory / "protocol.json", json.dumps(settings, sort_keys=True, indent=2) + "\n")
    retain(directory / "manifest.jsonl", jsonl(rows))
    mapping = mismatch_map((row["image"] for row in rows), config["seed"])
    cache = (args.core_run_dir.resolve() / suite) if args.core_run_dir else directory
    if args.smoke or not (cache / "basis-prefill.jsonl").is_file():
        cache = directory
        if suite in ("random", "popular") and not args.smoke:
            for earlier in ("adversarial", "random"):
                possible = args.run_dir.resolve() / earlier
                if earlier != suite and (possible / "basis-prefill.jsonl").is_file():
                    first_match = {r["image"]: r["text"] for r in reversed(rows)}
                    earlier_match = {r["image"]: r["text"] for r in reversed(data[earlier][-1])}
                    if first_match == earlier_match:
                        cache = possible
                        break
    engine = SharedEngine(inputs, thresholds, directions, config, cache, mapping)
    engine.equivalent = {}
    engine.set_gate(gate)
    engine.profile = frozen["profile"]
    cache_original_bases(engine, root, inventory, rows)
    engine.variants = {}
    for name in names:
        params = ABLATIONS.get(name, {})
        hook = params.get("method") or FORMAL_METHODS[name]
        profile = {key: params.get(key, value) for key, value in frozen["profile"].items()}
        engine.variants[name] = (hook, profile)
        retain(directory / name / "effective.json", jsonl([{
            "hook": hook, "profile": profile, "cached_basis_prefill_sha256": sha256(cache / "basis-prefill.jsonl"),
            "sharing_rule": "identical FP16 writeback bytes at every prefill and decode intervention position",
        }]))
    if not args.smoke:
        seed_from_pope(args.run_dir.resolve(), suite, names, rows, (*study[:3], config, *study[4:]))
    results = {name: [] for name in names}
    primary_forwards = 0
    for index, row in enumerate(rows, 1):
        paths = {name: case_path(directory, name, row) for name in names}
        resolved = {name: read_case(path, row) for name, path in paths.items()}
        pending = [name for name, record in resolved.items() if record is None or args.retry_failures and record["status"] != "ok"]
        while pending:
            def run_sample(request, image):
                return {"methods": engine.generate_equivalent(request, image, pending)}

            record = execute_case(root, inventory, row, run_sample)
            primary_forwards += 1
            if record["status"] == "ok":
                finished = {name: {**row, **value, "status": "ok"} for name, value in record["methods"].items()}
            else:
                finished = {pending[0]: record}
            if args.smoke and record["status"] == "ok":
                def run_single(request, image):
                    return engine.generate_equivalent(request, image, [check_name])[check_name]

                for check_name, candidate in finished.items():
                    independent = execute_case(root, inventory, row, run_single)
                    audit_fields = (*TRACE_FIELDS, "status", "actual_trigger", "actual_norm", "risk_after", "B_after")
                    if independent["status"] != "ok" or independent["generated_token_ids"] != candidate["generated_token_ids"] or any(
                        left[key] != right[key] for left, right in zip(independent["trace"], candidate["trace"]) for key in audit_fields
                    ):
                        raise RuntimeError(f"A shared decode differs from independent GPU replay: {check_name}/{row['id']}.")
            for name, value in finished.items():
                save_tensor(paths[name], value)
                resolved[name] = value
            pending = [name for name in pending if name not in finished]
        for name in names:
            results[name].append(resolved[name])
        if index % 50 == 0 or index == len(rows):
            print(f"{suite}: {index}/{len(rows)}, {primary_forwards} new model generations", flush=True)
    for name, records in results.items():
        counts = dict(Counter(row["status"] for row in records))
        target = directory / name
        atomic_write(target / "results.jsonl", jsonl(records))
        atomic_write(target / "failures.jsonl", jsonl(row for row in records if row["status"] != "ok"))
        save_json(target / "coverage.json", {"expected": len(rows), "counts": counts,
                                             "equivalent_decodes": sum("shared_decode_primary" in row for row in records),
                                             "pope_reuses": sum("reused_from" in row for row in records)})
    if any(row["status"] != "ok" for group in results.values() for row in group):
        raise RuntimeError(f"Incomplete formal coverage in {suite}. See per-method failure files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--core-run-dir", type=Path)
    parser.add_argument("--suites", nargs="+", required=True, choices=SUITES)
    parser.add_argument("--methods", nargs="+", choices=(*CORE, *(name for name in ABLATIONS if name != "image-uncentered")))
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study = verified_study(args.stage2_dir.resolve(), args.stage5_dir.resolve())
    torch.manual_seed(study[3]["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for suite in args.suites:
            run_shared(args, suite, study)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
