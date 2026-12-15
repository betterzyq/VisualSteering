"""Freeze new COCO train2014 development groups without touching v1 data."""
import argparse
from pathlib import Path
import random
from zipfile import ZipFile

from check_stage0 import git, ROOT, sha256
from stage1_data import load_json, read_jsonl, jsonl, save_json
from stage2_data import caption_rows, coco_index, make_pairs, materialize_images, image_id
from stage5_data import retain, validate_pairs, with_metadata

CONFIG = ROOT / "configs/stage9.json"


def pools(old, revis, extra=()):
    source = old / "stage2-coco-llava"
    inputs = load_json(source / "inputs.json")
    archive = Path(inputs["annotations"])
    public = revis / "data/coco_pope_calibration_merged.jsonl"
    expected = inputs["config"]["sources"]
    if sha256(archive) != expected["coco_annotations_sha256"] or sha256(public) != expected["revis_calibration_sha256"]:
        raise ValueError("Pinned annotation or author calibration changed.")
    blocked = set(image_id(r["image"]) for r in read_jsonl(public))
    hashes = set()
    for folder in (source, old / "stage5-development/formal-pairs", *extra):
        prior = load_json(folder / "images.json").values()
        blocked.update(x["image_id"] for x in prior)
        hashes.update(x["sha256"] for x in prior)
    hashes.update(r["image_sha256"] for r in read_jsonl(old / "stage6-extensions/mme/manifest.jsonl"))
    with ZipFile(archive) as z:
        names, labels, present, positive, caps = coco_index(z, "train2014")
    allowed = sorted((set(names) & positive.keys() & caps.keys()) - blocked)
    return inputs, allowed, hashes, (names, labels, present, positive, caps)


def validate(rows, blocked, hashes):
    ids, seen = set(), set()
    for row in rows:
        key, digest = row["image_id"], row["image_sha256"]
        if not digest or key in ids or key in blocked or digest in hashes or digest in seen:
            raise ValueError("Missing, duplicate or previously used image.")
        ids.add(key)
        seen.add(digest)


def prepare(old, revis, folder, smoke):
    cfg = load_json(CONFIG)
    inputs, available, hashes, (names, labels, present, positive, caps) = pools(old, revis)
    sample = random.Random(cfg["seed"]).sample(available, cfg["captions"] + cfg["pair_pool"])
    captions = caption_rows(sample[:cfg["captions"]], names, caps, "train2014", "s9")
    pairs = make_pairs(sample[cfg["captions"]:], names, labels, present, positive, cfg["pairs"])
    for r in pairs:
        for k in ("id", "pair_id"):
            r[k] = r[k].replace("dev-pair:", "s9-pair:")
    if smoke:
        captions, pairs = captions[:8], pairs[:4]
    groups = {"caption": captions, "pairs": pairs}
    with ZipFile(inputs["image_archives"]["train2014"]["path"]) as train:
        inventory = materialize_images(folder, groups, train, None)
    rows = [r for key, part in groups.items() for r in with_metadata(part, key, inventory)]
    validate(rows, {r["image_id"] for r in rows} - set(available), hashes)
    check = validate_pairs(pairs)
    retain(folder / "manifest.jsonl", jsonl(rows))
    save_json(folder / "images.json", inventory)
    meta = dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")), smoke=smoke,
                config_sha256=sha256(CONFIG), manifest_sha256=sha256(folder / "manifest.jsonl"),
                inventory_sha256=sha256(folder / "images.json"), source=inputs["config"]["sources"],
                captions=len(captions), excluded_hashes=len(hashes), available=len(available), **check)
    save_json(folder / "data.json", meta)
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("old", "revis", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.old.resolve()) or (args.output / "data.json").exists():
        parser.error("Use a fresh v2 destination.")
    prepare(args.old, args.revis, args.output, args.smoke)
