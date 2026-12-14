"""Fixed-prefix comparisons and live decoder hook acceptance checks."""

import torch

from run_stage2 import execute_case, save_tensor
from stage1_data import atomic_write, jsonl, save_json
from stage4_control import METHODS, MINIMUM, STRICT


def offline_prefill(engine, source, inventory, samples, run):
    by_image = {}
    for sample in samples:
        by_image.setdefault(sample["image"], sample)
    references = []
    observations = []
    for index, sample in enumerate(by_image.values(), 1):
        def capture(row, image):
            out, h, _ = engine.generate(row, image, "baseline", max_tokens=1, capture=True)
            return {**out, "state": h}

        case = execute_case(source, inventory, sample, capture)
        if case["status"] == "ok":
            h = case.pop("state")
            references.append((sample, h, case))
        observations.append(case)
        if index % 10 == 0 or index == len(by_image):
            print(f"Offline original prefill: {index}/{len(by_image)}", flush=True)
    atomic_write(run / "basis-prefill.jsonl", jsonl(observations))
    if len(references) != len(by_image):
        raise RuntimeError("Some offline image bases failed. See basis-prefill.jsonl.")
    metadata = {image: entry[2] for image, entry in sorted(engine.bases.items())}
    ranks = {info["effective_rank"] for info in metadata.values()}
    if ranks != {engine.config["rank"]} or len(metadata) != len(by_image):
        raise RuntimeError("The offline basis cache has inconsistent ranks or image coverage.")
    save_json(run / "basis-index.json", metadata)
    return references


def live_case(engine, source, inventory, sample, method, **settings):
    def run(row, image):
        out, _, logits = engine.generate(row, image, method, audit=True, **settings)
        return {"out": out, "logits": logits}

    case = execute_case(source, inventory, sample, run)
    if case["status"] != "ok":
        raise RuntimeError(f"Live audit failed: {case['error']}")
    return case["out"], case["logits"]


def fixed_prefix_and_audit(engine, source, inventory, references, run):
    rows, shadow = [], []
    forwards = engine.online_forwards
    for index, (sample, h, record) in enumerate(references[:engine.config["fixed_prefix_count"]]):
        current = engine.current_basis(sample, record)
        observed = h.to(engine.model.device)
        comparisons = {}
        for method in METHODS:
            _, comparisons[method] = engine.evaluate_state(observed, sample, current, method)
        if len({case["B_before"] for case in comparisons.values()}) != 1:
            raise RuntimeError("Fixed-prefix scoring changed between methods.")
        if len({comparisons[method]["constraint_basis_id"] for method in STRICT}) != 3:
            raise RuntimeError("The three protection methods did not use distinct bases.")
        rows.append({
            "id": sample["id"], "image": sample["image"], "image_sha256": sample["image_sha256"],
            "prompt_ids_sha256": record["prompt_ids_sha256"], "methods": comparisons,
        })
        if index < engine.config["tensor_diagnostic_count"]:
            save_tensor(run / "diagnostic-tensors" / f"{index}.pt", {"id": sample["id"], "state": h})
            alternate = observed.to(torch.bfloat16)
            theta = torch.dot(engine.w, alternate.double()).item() + 0.25
            audits = {}
            for method in MINIMUM:
                _, audits[method] = engine.evaluate_state(alternate, sample, current, method, theta=theta)
            shadow.append({"sample": sample["id"], "dtype": str(alternate.dtype), "methods": audits})
    if engine.online_forwards != forwards:
        raise RuntimeError("The fixed-prefix comparison unexpectedly invoked the model.")
    atomic_write(run / "fixed-prefix.jsonl", jsonl(rows))

    result = {"fixed_prefixes": len(rows), "fixed_prefix_extra_forwards": 0, "bf16_shadow": shadow}
    limit = engine.config["audit_max_new_tokens"]
    hook_count = len(engine.layer._forward_hooks)
    controls = []
    for sample, _, _ in references[:2]:
        baseline, logits = live_case(
            engine, source, inventory, sample, "baseline", bare=True, max_tokens=limit
        )
        equality = {}
        for method in METHODS:
            options = {"enabled": False} if method == "revis-formula" else {"rho": 0.0}
            output, first = live_case(
                engine, source, inventory, sample, method, max_tokens=limit, **options
            )
            matches = output["generated_token_ids"] == baseline["generated_token_ids"] and torch.equal(first, logits)
            if not matches or any(step["actual_trigger"] for step in output["trace"]):
                raise RuntimeError(f"Zero intervention changed generation for {method}.")
            equality[method] = matches
        controls.append({"sample": sample["id"], "image": sample["image"], "baseline": baseline, "checks": equality})
    result["zero_equivalence"] = controls

    sample, h, _ = references[0]
    w_dot_h = torch.dot(engine.w, h.to(engine.model.device).double()).item()
    forced = {}
    for name, offset, budget, expected in (
        ("safe", -0.125, 1.0, "safe"),
        ("unreachable", 1.0, 0.01, "total_unreachable"),
    ):
        observed, _ = live_case(engine, source, inventory, sample, "image-strict",
                                max_tokens=1, theta=w_dot_h + offset, rho=budget)
        if observed["trace"][0]["status"] != expected:
            raise RuntimeError(f"Controlled {name} audit did not take its expected branch.")
        forced[name] = {"sample": sample["id"], "output": observed}
    for row, h, record in references:
        observed = h.to(engine.model.device)
        current = engine.current_basis(row, record)
        dot = torch.dot(engine.w, observed.double()).item()
        for gap in (0.05, 0.1, 0.2, 0.4, 0.01, 0.02, 0.5):
            _, step = engine.evaluate_state(observed, row, current, "unprotected-min", theta=dot + gap, rho=2.0)
            if step["status"] != "applied":
                continue
            out, _ = live_case(engine, source, inventory, row, "unprotected-min", max_tokens=1,
                               theta=dot + gap, rho=2.0)
            if out["trace"][0]["status"] != "applied" or not out["trace"][0]["writeback"]["boundary_met"]:
                raise RuntimeError("A reachable control did not reach the boundary in the real model hook.")
            forced["reached_boundary"] = {"sample": row["id"], "output": out}
            break
        if "reached_boundary" in forced:
            break
    if "reached_boundary" not in forced:
        raise RuntimeError("No live FP16 boundary-reaching control was found.")
    result["controlled_traces"] = forced

    def interrupted(row, image):
        engine.generate(row, image, "image-strict", max_tokens=limit, interrupt=True)
        raise AssertionError("Controlled interruption did not reach decode.")

    stopped = execute_case(source, inventory, sample, interrupted)
    if stopped.get("error", {}).get("message") != "Stage 4 controlled interruption":
        raise RuntimeError("The decoder did not raise the planned interruption.")
    after, _ = live_case(engine, source, inventory, sample, "baseline", bare=True, max_tokens=limit)
    if after["generated_token_ids"] != controls[0]["baseline"]["generated_token_ids"]:
        raise RuntimeError("Generation changed after switching images and interrupting a hook.")
    if len(engine.layer._forward_hooks) != hook_count or engine.model.model.vision_tower._forward_hooks:
        raise RuntimeError("A decoder or vision hook leaked after generation.")
    result.update(interruption_cleanup="passed", decoder_hooks_before_and_after=hook_count)
    save_json(run / "audit.json", result)
    print("Fixed-prefix, true writeback, zero-budget, and exception cleanup audits passed.", flush=True)
