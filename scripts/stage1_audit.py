"""Real-model checks for token invariance and prefill/decode intervention timing."""

from hashlib import sha256

import torch

from stage1_data import read_image


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def timing_check(result):
    width = result["input_token_count"]
    trace = result["trace"]
    require(len(trace) == len(result["generated_token_ids"]) >= 3, "Expected 3 cached calls.")
    first, *remaining = trace
    require(
        first["phase"] == "prefill"
        and first["hidden_shape"][1] == width
        and (first["cache_position_first"], first["cache_position_last"]) == (0, width - 1),
        "Prefill did not cover the actual processor sequence.",
    )
    for i, step in enumerate(remaining):
        require(
            step["phase"] == "decode" and step["hidden_shape"][1] == 1
            and step["scored_positions"] == 1 and step["cache_class"] != "NoneType"
            and step["cache_position_first"] == step["cache_position_last"] == width + i,
            f"Unexpected decoder cache position at decode step {i}.",
        )


def score_shift(before, after):
    change = after - before
    return {"l2": change.norm().item(), "max_abs": change.abs().max().item()}


def capture_timing(model, inputs, manifest, report):
    row_a = manifest[0]
    row_b = next(row for row in manifest if row["image"] != row_a["image"])
    setting = inputs["config"]["audit"]
    tau = setting["trigger_tau"]
    report["controlled_parameters"] = setting
    report["samples"] = []
    prepared = []
    reference_logits = []
    counts = len(model.layer._forward_hooks)

    for row in (row_a, row_b):
        sample = model.prepare(read_image(inputs, row), row["text"])
        prepared.append(sample)
        fingerprint = sha256(sample[1].pixel_values.cpu().numpy().tobytes()).hexdigest()
        states = {"sample": row, "pixel_tensor_sha256": fingerprint}
        report["samples"].append(states)
        baseline, logits = model.generate(sample, "baseline", audit=True)
        reference_logits.append(logits)
        states["baseline"] = baseline
        for name, method, alpha in (
            ("empty-hook", "empty", None),
            ("repo-alpha-zero", "revis-repo", 0.0),
            ("formula-alpha-zero", "revis-formula", 0.0),
        ):
            run, scores = model.generate(sample, method, alpha=alpha, tau=tau, audit=True)
            run["first_logits_equal_to_baseline"] = torch.equal(scores, logits)
            states[name] = run
            require(
                run["generated_token_ids"] == baseline["generated_token_ids"]
                and run["first_logits_equal_to_baseline"],
                f"{name} changed generation with an empty or zero intervention.",
            )
            if alpha == 0:
                timing_check(run)
                require(
                    all(step["gated_positions"] > 0 and step["changed_positions"] == 0
                        for step in run["trace"]),
                    f"{name} did not exercise a triggered zero-strength write.",
                )
    require(
        report["samples"][0]["pixel_tensor_sha256"] != report["samples"][1]["pixel_tensor_sha256"],
        "The isolation audit requires different image inputs.",
    )

    sample_a = prepared[0]
    baseline_a = report["samples"][0]["baseline"]
    repo_forced, _ = model.generate(
        sample_a, "revis-repo", alpha=inputs["config"]["alpha"], tau=tau, audit=True
    )
    report["repo_forced"] = repo_forced
    timing_check(repo_forced)
    repo_prefill = repo_forced["trace"][0]
    require(
        repo_prefill["scored_positions"] == repo_prefill["gated_positions"]
        == repo_prefill["changed_positions"] == repo_forced["input_token_count"]
        and repo_prefill["changed_image_positions"] == repo_forced["image_token_count"],
        "The original REVIS hook did not write all deliberately triggered prefill positions.",
    )
    trials = []
    report["controlled_trials"] = trials
    for alpha in setting["changed_first_token_alphas"]:
        edited_a, edited_logits = model.generate(sample_a, "revis-formula", alpha=alpha, tau=tau, audit=True)
        timing_check(edited_a)
        trial = {
            "alpha": alpha,
            "first_logits_shift": score_shift(reference_logits[0], edited_logits),
            "output": edited_a,
        }
        trials.append(trial)
        require(
            all(step["scored_positions"] == step["gated_positions"] == step["changed_positions"] == 1
                and step["last_position_changed"] and step["changed_image_positions"] == 0
                for step in edited_a["trace"]),
            "The forced formula intervention did not write exactly the final state.",
        )
        if edited_a["generated_token_ids"][0] != baseline_a["generated_token_ids"][0]:
            break
    else:
        raise RuntimeError("The controlled amplitude sweep did not change the first generated ID.")

    decode_only, first_logits = model.generate(
        sample_a, "revis-formula", alpha=alpha, tau=tau, audit=True, skip_prefill=True
    )
    report["decode_only"] = decode_only
    report["decode_only"]["first_logits_equal_to_baseline"] = torch.equal(first_logits, reference_logits[0])
    timing_check(decode_only)
    require(
        decode_only["first_logits_equal_to_baseline"]
        and decode_only["generated_token_ids"][0] == baseline_a["generated_token_ids"][0]
        and decode_only["trace"][0]["changed_positions"] == 0
        and all(step["changed_positions"] == 1 for step in decode_only["trace"][1:]),
        "Decode-only intervention failed to isolate the prefill effect on the first token.",
    )
    sample_b = model.prepare(read_image(inputs, row_b), row_a["text"])
    require(torch.equal(sample_a[1].input_ids, sample_b[1].input_ids), "The image swap changed prompt IDs.")
    edited_b, scores_b = model.generate(sample_b, "revis-formula", alpha=alpha, tau=tau, audit=True)
    rerun_a = model.prepare(read_image(inputs, row_a), row_a["text"])
    repeat_a, repeat_logits = model.generate(rerun_a, "revis-formula", alpha=alpha, tau=tau, audit=True)
    timing_check(edited_b)
    timing_check(repeat_a)
    report["image_isolation"] = {
        "order": [row_a["image"], row_b["image"], row_a["image"]],
        "other_image": edited_b,
        "same_prompt_other_image_first_logits_shift": score_shift(edited_logits, scores_b),
        "repeated_first_image": repeat_a,
        "first_image_logits_repeat_exact": torch.equal(repeat_logits, edited_logits),
        "first_image_ids_repeat_exact": repeat_a["generated_token_ids"] == edited_a["generated_token_ids"],
        "layer_hooks_before": counts,
        "layer_hooks_after": len(model.layer._forward_hooks),
    }
    checks = report["image_isolation"]
    require(
        checks["first_image_logits_repeat_exact"] and checks["first_image_ids_repeat_exact"]
        and checks["layer_hooks_before"] == checks["layer_hooks_after"]
        and checks["same_prompt_other_image_first_logits_shift"]["max_abs"] > 0,
        "A–B–A generation or hook cleanup failed.",
    )
