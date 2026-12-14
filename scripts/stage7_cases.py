"""Select formal cases and count measured soft-budget writebacks on shared prefixes."""

from collections import defaultdict
from pathlib import Path

from stage1_data import read_jsonl
from stage6_metrics import is_correct, parsed


def by_id(method, *, qa=True):
    return {row["id"]: parsed(row) if qa else row for row in read_jsonl(Path(method["file"]))}


def describe(before, after, method):
    return {"id": before["id"], "image_id": before["image_id"], "label": before["label"],
            "question": before["text"], "before": before["prediction"], "after": after["prediction"],
            "raw_before": before["answer"], "raw_after": after["answer"], "method": method}


def checks(soft, strict, base=None):
    matches, regressions, projections, events = 0, 0, [], []
    rescued = []
    for row_id, row in soft.items():
        if not row["trace"] or not strict[row_id]["trace"]:
            continue
        written, blocked = row["trace"][0], strict[row_id]["trace"][0]
        # Both arms reach this location without a prior steering writeback.
        if (written["phase"] != "prefill" or blocked["phase"] != "prefill"
                or row["prompt_ids_sha256"] != strict[row_id]["prompt_ids_sha256"]
                or written["B_before"] != blocked["B_before"]):
            raise ValueError(f"Unexpected prefill alignment for {row_id}.")
        if written["actual_trigger"] and "visual_budget" in blocked.get("rejection_reasons", ()):
            matches += 1
            rescued.append(row_id)
            projection = written["visual_projection_change"]
            projections.append(projection)
            if base is not None:
                regressions += is_correct(base[row_id]) and not is_correct(row)
            if len(events) < 4:
                events.append({"id": row_id, "image_id": row["image_id"], "soft": written, "strict": blocked,
                               "generated_soft": row["answer"], "generated_strict": strict[row_id]["answer"]})
    all_writes = [step for row in soft.values() for step in row["trace"] if step["actual_trigger"]]
    return {"count": matches, "rescued_ids": rescued, "regressions": regressions, "max_projection": max(projections, default=None),
            "total_actual_writes": len(all_writes),
            "largest_actual_projection": max((step["visual_projection_change"] for step in all_writes), default=None),
            "examples": events}


def mechanism_comparison(soft, controls):
    token_matches = {method: sum(row["generated_token_ids"] == rows[row_id]["generated_token_ids"]
                                 for row_id, row in soft.items()) for method, rows in controls.items()}
    candidates = reachable = matched = 0
    for row_id, row in soft.items():
        steps = [row["trace"][0], *(rows[row_id]["trace"][0] for rows in controls.values())]
        if not steps[0]["candidate_trigger"]:
            continue
        candidates += 1
        if any(step["B_before"] != steps[0]["B_before"] for step in steps[1:]):
            raise ValueError(f"Mechanism comparison uses different prefill states for {row_id}.")
        if all(step["actual_trigger"] for step in steps):
            reachable += 1
            norms = [step["actual_norm"] for step in steps]
            matched += max(norms) - min(norms) <= 0.1 * max(norms)
    return {"rows": len(soft), "prefill_candidates": candidates, "reachable_all": reachable,
            "norm_matched": matched, "identical_generated_tokens": token_matches}


def caption_endings(methods, eos_token_id):
    def sequences(name):
        return {key: value["generated_token_ids"] for key, value in by_id(methods[name], qa=False).items()}

    base, repo = sequences("baseline"), sequences("revis-repo")
    early = [key for key, ids in repo.items() if ids[-1] == eos_token_id and len(ids) < len(base[key])]
    prefix = [key for key in early if repo[key][:-1] == base[key][:len(repo[key]) - 1]]
    return {"eos_token_id": eos_token_id, "ended": sum(ids[-1] == eos_token_id for ids in repo.values()),
            "earlier_than_baseline": len(early), "same_prefix_earlier_eos": len(prefix), "example_ids": prefix[:5]}


def case_report(report):
    suites = report["suites"]
    writebacks, mechanism = {}, {}
    family = ("unprotected-min", "mismatch-protected", "random-protected")
    for name in ("adversarial", "chair", "pairs"):
        methods = suites[name]["methods"]
        qa = name != "chair"
        baseline = by_id(methods["baseline"]) if qa else None
        soft = by_id(methods["image-protected"], qa=qa)
        writebacks[name] = checks(soft, by_id(methods["image-strict"], qa=qa), baseline)
        mechanism[name] = mechanism_comparison(soft, {method: by_id(methods[method], qa=qa) for method in family})
    captions = suites["chair"]["image_protected_caption_events"]
    writebacks["chair"]["regressions"] = sum(
        row["id"] in writebacks["chair"]["rescued_ids"] and row["change"] == "introduced" for row in captions)
    methods = suites["adversarial"]["methods"]
    baseline = by_id(methods["baseline"])
    examples = defaultdict(list)
    for method in ("image-protected", "revis-formula", "vcd-greedy"):
        for row_id, row in by_id(methods[method]).items():
            original = baseline[row_id]
            correct_before, correct_after = is_correct(original), is_correct(row)
            if not correct_before and correct_after:
                examples["成功纠错"].append(describe(original, row, method))
            if correct_before and not correct_after:
                examples["正确答案被误改"].append(describe(original, row, method))
            if method == "image-protected":
                trace = row["trace"]
                if row["label"] == "yes" and row["prediction"] == "no" and not any(t["actual_trigger"] for t in trace):
                    examples["未写回且漏报正例"].append({**describe(original, row, method), "trace": trace})
                if row["label"] == "no" and row["prediction"] == "yes" and not any(t["candidate_trigger"] for t in trace):
                    examples["幻觉未触发门控"].append({**describe(original, row, method), "trace": trace})
    methods = suites["pairs"]["methods"]
    baseline = by_id(methods["baseline"])
    strict, soft = (by_id(methods[key]) for key in ("image-strict", "image-protected"))
    pairs = defaultdict(list)
    for row_id, row in soft.items():
        pairs[row["pair_id"]].append({**describe(baseline[row_id], row, "image-protected"), "pair_id": row["pair_id"],
                                      "strict": strict[row_id]["prediction"]})
    rescue_ids = {item["id"] for item in writebacks["pairs"]["examples"]}
    ranked = sorted(pairs.values(), key=lambda pair: (
        not any(row["id"] in rescue_ids for row in pair), pair[0]["pair_id"],
    ))
    return {"caption_events": captions, "writebacks": writebacks, "mechanism": mechanism, "pairs": [row for pair in ranked[:4] for row in pair],
            "examples": {name: {"count": len(examples[name]), "rows": examples[name][:4]}
                         for name in ("成功纠错", "正确答案被误改", "未写回且漏报正例", "幻觉未触发门控")}}
