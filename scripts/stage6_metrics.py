"""Full-coverage score components and paired cluster bootstrap for Stage 6."""

from collections import Counter, defaultdict

import numpy as np

from run_stage1 import metrics, parse_answer
from stage5_report import clean, mean, ratio


def is_correct(row):
    return row["status"] == "ok" and row["prediction"] == row["label"]


def parsed(row):
    if row["status"] == "ok":
        prediction = parse_answer(row["answer"])
        if "prediction" in row and row["prediction"] != prediction:
            raise ValueError(f"Stored prediction differs from the pinned parser: {row['id']}")
        row = {**row, "prediction": prediction}
    return clean(row)


def qa_result(rows, reference):
    result = metrics(rows)
    old = [is_correct(reference[row["id"]]) for row in rows]
    new = [is_correct(row) for row in rows]
    correction = sum(now and not was for was, now in zip(old, new))
    corruption = sum(was and not now for was, now in zip(old, new))
    refusals = sum(row["refusal"] for row in rows)
    result.update(
        correction=correction, corruption=corruption,
        reference_incorrect=len(old) - sum(old), reference_correct=sum(old),
        correction_rate=ratio(correction, len(old) - sum(old)), corruption_rate=ratio(corruption, sum(old)),
        refusals=refusals, other_unparseable=result["unparseable"] - refusals,
    )
    terms = {
        "f1": [(2 * int(row["label"] == "yes" and is_correct(row)),
                int(row["label"] == "yes") + int(row["status"] == "ok" and row["prediction"] == "yes")) for row in rows],
        "accuracy": [(int(value), 1) for value in new],
    }
    return result, [row["image_id"] for row in rows], terms


def pair_groups(rows):
    grouped = defaultdict(dict)
    for row in rows:
        pair, label = row["pair_id"], row["label"]
        if label in grouped[pair]:
            raise ValueError(f"Duplicate side in {pair}.")
        grouped[pair][label] = row
    if any(set(sides) != {"yes", "no"} for sides in grouped.values()):
        raise ValueError("The fixed pair manifest contains an incomplete pair.")
    return grouped


def pair_clusters(grouped):
    parents = {key: key for key in grouped}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    owners = {}
    for key, sides in grouped.items():
        for row in sides.values():
            for image in (("id", row["image_id"]), ("sha256", row["image_sha256"])):
                prior = owners.setdefault(image, key)
                parents[root(prior)] = root(key)
    return [root(key) for key in grouped]


def pair_result(rows, reference):
    grouped = pair_groups(rows)
    counts = Counter()
    good, margins = [], []
    for sides in grouped.values():
        yes, no = sides["yes"], sides["no"]
        current = tuple(sides.values())
        was = all(is_correct(reference[row["id"]]) for row in current)
        now = all(map(is_correct, current))
        good.append((int(now), 1))
        counts.update(reference_correct=was, correction=now and not was, corruption=was and not now)
        if any(row["status"] != "ok" for row in current):
            counts["failed_pairs"] += 1
            continue
        if all("yes_no_logit_margin" in row for row in current):
            margins.append(yes["yes_no_logit_margin"] - no["yes_no_logit_margin"])
        flip = {row["prediction"] for row in current} == {"yes", "no"}
        counts.update(
            refusals=any(row["refusal"] for row in current),
            unparseable=any(row["prediction"] == "unknown" for row in current),
            any_yes_no_flip=flip, wrong_direction_flip=flip and not now,
        )
    n = len(grouped)
    correct = sum(x for x, _ in good)
    fields = ("reference_correct", "correction", "corruption", "failed_pairs", "refusals", "unparseable",
              "any_yes_no_flip", "wrong_direction_flip")
    result = {key: counts[key] for key in fields}
    result.update(
        expected_pairs=n, covered_pairs=n - counts["failed_pairs"], both_correct=correct,
        both_correct_rate=ratio(correct, n), correct_flip_rate=ratio(correct, n),
        corruption_rate=ratio(counts["corruption"], counts["reference_correct"]),
        correction_rate=ratio(counts["correction"], n - counts["reference_correct"]),
        mean_positive_minus_negative_logit_margin=mean(margins),
    )
    return result, pair_clusters(grouped), {"both_correct_rate": good}


def trigger_result(rows):
    candidates, applied, statuses, rejected = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        for step in row.get("trace", ()):
            phase = step["phase"]
            statuses[(phase, step["status"])] += 1
            candidates[phase] += step["candidate_trigger"]
            applied[phase] += step["actual_trigger"]
            rejected.update(step.get("rejection_reasons", ()))
    return {phase: {
        "candidate_positions": candidates[phase], "applied_positions": applied[phase],
        "apply_rate_given_candidate": ratio(applied[phase], candidates[phase]),
        "total_unreachable_rate_given_candidate": ratio(statuses[phase, "total_unreachable"], candidates[phase]),
        "writeback_reject_rate_given_candidate": ratio(statuses[phase, "writeback_rejected"], candidates[phase]),
        "statuses": {status: n for (p, status), n in statuses.items() if p == phase},
    } for phase in ("prefill", "decode")} | {"writeback_reasons": dict(rejected)}


def paired_intervals(clusters, candidate, reference, *, replicates, seed):
    codes = {value: index for index, value in enumerate(dict.fromkeys(clusters))}
    indices = [codes[value] for value in clusters]
    keys = tuple(candidate)
    if set(keys) != set(reference) or not codes:
        raise ValueError("Bootstrap requires two aligned sets of metric contributions.")
    cluster_terms = np.zeros((len(codes), 2, len(keys), 2), dtype=np.int64)
    for side, table in enumerate((candidate, reference)):
        for column, name in enumerate(keys):
            terms = np.array(table[name], dtype=np.int64)
            if terms.shape != (len(clusters), 2):
                raise ValueError(f"Bootstrap contributions differ from manifest length: {name}.")
            np.add.at(cluster_terms[:, side, column], indices, terms)
    rng = np.random.default_rng(seed)

    def difference(totals):
        numerators, denominators = totals[..., 0], totals[..., 1]
        ratios = np.divide(numerators, denominators, out=np.full(numerators.shape, np.nan), where=denominators != 0)
        return ratios[..., 0, :] - ratios[..., 1, :]

    draws = np.empty((replicates, len(keys)))
    for start in range(0, replicates, 200):
        stop = min(start + 200, replicates)
        sampled = rng.integers(len(codes), size=(stop - start, len(codes)))
        draws[start:stop] = difference(cluster_terms[sampled].sum(axis=1))
    points = difference(cluster_terms.sum(axis=0))
    output = {}
    for index, name in enumerate(keys):
        valid = draws[:, index][np.isfinite(draws[:, index])]
        output[name] = {
            "difference": float(points[index]) if np.isfinite(points[index]) else None,
            "percentile_95": np.quantile(valid, (0.025, 0.975)).tolist() if len(valid) else None,
            "valid_replicates": len(valid), "clusters": len(codes),
        }
    return output
