"""Freeze a small image-grouped POPE smoke set and verify the pinned inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from PIL import Image

from check_stage0 import ROOT, git, inventory_pope, sha256, verify_shards


STAGE0 = ROOT / "configs/stage0.json"
STAGE1 = ROOT / "configs/stage1.json"
SUBSETS = ("random", "popular", "adversarial")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def save_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def select_questions(manifests, config):
    by_subset = {}
    for subset in SUBSETS:
        by_subset[subset] = defaultdict(list)
        for row in manifests[subset]:
            by_subset[subset][row["image"]].append(row)
    common_images = sorted(set.intersection(*(set(group) for group in by_subset.values())))
    rng = random.Random(config["seed"])
    result = []
    images = rng.sample(common_images, config["image_count"])
    for index, image in enumerate(images):
        asked = set()
        for subset_index, subset in enumerate(SUBSETS):
            label = "yes" if (index + subset_index) % 2 == 0 else "no"
            choices = [
                row for row in by_subset[subset][image]
                if row["label"] == label and row["text"] not in asked
            ]
            if not choices:
                raise ValueError(f"No distinct {label} question for {image} in {subset}.")
            row = rng.choice(choices)
            asked.add(row["text"])
            result.append({**row, "subset": subset, "id": f"{subset}:{row['question_id']}"})
    return result


def prepare(args):
    stage0 = load_json(STAGE0)
    config = load_json(args.config)
    inventory, manifests = inventory_pope(args.pope_dir, args.image_dir, stage0["pope_subsets"])
    manifest = select_questions(manifests, config)
    weights = verify_shards(args.model_dir, stage0["model"]["shards"])

    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path = directory / "manifest.jsonl"
    atomic_write(manifest_path, jsonl(manifest))
    native = directory / "native-manifests"
    native_digests = {}
    for subset in SUBSETS:
        path = native / f"coco_pope_{subset}.json"
        atomic_write(path, jsonl(
            {key: row[key] for key in ("question_id", "image", "text", "label")}
            for row in manifest if row["subset"] == subset
        ))
        native_digests[subset] = sha256(path)
    image_hashes = {}
    for image in sorted({row["image"] for row in manifest}):
        path = args.image_dir / image
        image_hashes[image] = sha256(path) if path.is_file() else None

    save_json(directory / "inputs.json", {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config": config,
        "config_sha256": sha256(args.config),
        "stage0_config_sha256": sha256(STAGE0),
        "manifest_sha256": sha256(manifest_path),
        "native_manifest_sha256": native_digests,
        "model": stage0["model"],
        "model_dir": str(args.model_dir.resolve()),
        "model_shard_stats": {
            name: {**item, "mtime_ns": (args.model_dir / name).stat().st_mtime_ns}
            for name, item in weights.items()
        },
        "model_assets": {
            file.name: sha256(file)
            for file in sorted(args.model_dir.iterdir())
            if file.is_file() and file.suffix in {".json", ".jinja", ".model"}
        },
        "upstreams": stage0["upstreams"],
        "source_pope": inventory,
        "image_dir": str(args.image_dir.resolve()),
        "image_sha256": image_hashes,
    })
    print(f"{manifest_path}: {len(manifest)} questions, {len(image_hashes)} images")


def load_inputs(directory):
    inputs = load_json(directory / "inputs.json")
    manifest = directory / "manifest.jsonl"
    if sha256(manifest) != inputs["manifest_sha256"]:
        raise ValueError("The frozen manifest changed.")
    model = Path(inputs["model_dir"])
    for name, info in inputs["model_shard_stats"].items():
        stat = (model / name).stat()
        if (stat.st_size, stat.st_mtime_ns) != (info["bytes"], info["mtime_ns"]):
            raise ValueError(f"The checkpoint changed after preparation: {name}")
    for name, digest in inputs["model_assets"].items():
        if sha256(model / name) != digest:
            raise ValueError(f"The model or processor asset changed: {name}")
    return inputs, read_jsonl(manifest)


def read_image(inputs, row):
    path = Path(inputs["image_dir"]) / row["image"]
    if sha256(path) != inputs["image_sha256"][row["image"]]:
        raise ValueError(f"The image changed after preparation: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE1)
    for flag in ("model-dir", "pope-dir", "image-dir", "run-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
