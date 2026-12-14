"""Resample MME by image across task categories and recompute both macro scores."""

import numpy as np

from stage6_mme import COGNITION, PERCEPTION, mme_groups, mme_prediction


def mme_intervals(methods, *, seed, replicates):
    images = {row["image_sha256"] for row in methods["baseline"]}
    ids = {image: i for i, image in enumerate(sorted(images))}
    categories = PERCEPTION + COGNITION
    arms = list(methods)
    # Each column corresponds to a category. The first plane contains pair counts.
    parts = np.zeros((len(ids), 1 + len(arms), len(categories)))
    for j, name in enumerate(arms):
        for (category, _), group in mme_groups(methods[name]).items():
            i = ids[group[0]["image_sha256"]]
            k = categories.index(category)
            correct = sum(mme_prediction(row) == row["label"] for row in group)
            parts[i, j + 1, k] += 50 * correct + 100 * (correct == 2)
            if j == 0:
                parts[i, 0, k] += 1

    def totals(weights):
        grouped = (weights @ parts.reshape(len(ids), -1)).reshape(-1, 1 + len(arms), len(categories))
        grouped = grouped[(grouped[:, 0] > 0).all(axis=1)]
        scores = grouped[:, 1:] / grouped[:, :1]
        return np.stack([scores[:, :, :len(PERCEPTION)].sum(axis=2),
                         scores[:, :, len(PERCEPTION):].sum(axis=2), scores.sum(axis=2)], axis=2)

    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, replicates, 200):
        size = min(200, replicates - start)
        sampled = rng.integers(len(ids), size=(size, len(ids)))
        weights = np.zeros_like(sampled, dtype=float)
        np.add.at(weights, (np.arange(size)[:, None], sampled), 1)
        draws.append(totals(weights))
    pooled = np.concatenate(draws)
    full = totals(np.ones((1, len(ids))))[0]
    result = {}
    for i, name in enumerate(arms):
        for ref in ("baseline", "revis-formula"):
            if ref == name:
                continue
            j = arms.index(ref)
            result[f"{name} - {ref}"] = {
                key: {"difference": float(full[i, k] - full[j, k]),
                      "percentile_95": np.quantile(pooled[:, i, k] - pooled[:, j, k], [0.025, 0.975]).tolist()}
                for k, key in enumerate(("perception", "cognition", "total"))}
    return {"replicates": replicates, "seed": seed, "valid_replicates": len(pooled),
            "clusters": len(ids), "paired_intervals": result}
