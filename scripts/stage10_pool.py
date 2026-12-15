"""Disjoint ten-percent blocks for natural errors and matched-word diagnostics."""
import argparse
from pathlib import Path
import random
from zipfile import ZipFile

from transformers import AutoTokenizer
import inflect

from check_stage0 import git, ROOT, sha256
from stage1_data import load_json, save_json, jsonl, read_jsonl, atomic_write
from stage2_data import materialize_images
from stage9_data import pools, validate
from stage9_score import ground_truth

CFG = ROOT / "configs/stage10.json"


def vocabulary(tokenizer, evaluator, cfg):
    # Closed lexicon specified before inference. Only complete word-initial pieces.
    engine = inflect.engine()
    tokens = {}
    for word, label in sorted(evaluator.inverse_synonym_dict.items()):
        if not word.isalpha() or word.lower() in cfg["excluded_words"] or len(word) < 3:
            continue
        for form in sorted({word.lower(), engine.plural_noun(word.lower())}):
            ids = tokenizer.encode(form, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != "▁" + form:
                continue
            if evaluator.caption_to_words(form)[1] != [label]:
                continue
            probe = (form == word.lower() and form[0] not in "aeiou"
                     and not engine.singular_noun(form) and label not in ("scissors", "skis"))
            tokens[ids[0]] = dict(word=form, label=label, probe=bool(probe))
    return tokens


def components(ids, truth, objects, rng):
    """Build within-block pairs. No image can occur in more than one component."""
    remaining = set(ids)
    for i in ids:
        if i not in remaining:
            continue
        remaining.remove(i)
        options = []
        for j in sorted(remaining):
            xor = (truth[i] - objects[j]) | (truth[j] - objects[i])
            options.append((bool(xor), len(truth[i] & truth[j]) / len(truth[i] | truth[j]), -j, xor))
        _, _, neg_j, xor = max(options, key=lambda item: item[:3])
        j = -neg_j
        remaining.remove(j)
        if xor:
            label = rng.choice(sorted(xor))
        else:
            label = rng.choice(sorted(truth[i]))
        yield i, j, label


def prepare(old, revis, previous, output, cfg, smoke=False):
    if output.resolve().is_relative_to(old.resolve()) or (output / "pool.json").exists():
        raise ValueError("Use a new v2 directory")
    inputs, available, hashes, (names, _, _, _, _) = pools(old, revis, (previous,))
    rng = random.Random(cfg["seed"])
    sizes = cfg["block_images"]
    count = (sum(sizes.values()) * cfg["blocks"]) if not smoke else 12
    images = rng.sample(available, count)
    output.mkdir(parents=True, exist_ok=True)
    evaluator, truth, scorer = ground_truth(old / "stage2-coco-llava", revis, output, images)
    objects = evaluator.imid_to_objects
    tok = AutoTokenizer.from_pretrained(inputs["model_dir"], local_files_only=True)
    vocab = vocabulary(tok, evaluator, cfg)
    rows, labels = [], {}
    start = 0
    for block in range(1, 1 + (1 if smoke else cfg["blocks"])):
        for split, size in sizes.items():
            size = 4 if smoke else size
            group = images[start:start+size]
            start += size
            for a, b, target in components(group, truth, objects, rng):
                for i, other in ((a, b), (b, a)):
                    rows.append(dict(id=f"s10-{i}", image=f"train2014/{names[i]}", image_id=i, block=block, split=split,
                                     partner=other, component=min(i, other), question=f"Is there a {target} in the image?"))
                    labels[i] = dict(instances=sorted(truth[i]), union=sorted(objects[i]), target=target,
                                     answer="yes" if target in objects[i] else "no")
    if len(rows) != count or len(set(x["image_id"] for x in rows)) != count:
        raise ValueError("Incomplete pool")
    save_json(output / "labels.json", labels)
    save_json(output / "vocabulary.json", vocab)
    atomic_write(output / "plan.jsonl", jsonl(rows))
    save_json(output / "excluded.json", sorted(hashes))
    info = dict(config_sha256=sha256(CFG), commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                smoke=smoke, count=count, available=len(available), scorer=scorer,
                inputs={file: sha256(output / file) for file in ("labels.json", "vocabulary.json", "plan.jsonl", "excluded.json")})
    save_json(output / "pool.json", info)
    print("Frozen pool", count, "images", len(vocab), "single tokens", info["inputs"])


def verify_pool(root):
    info = load_json(root / "pool.json")
    if info["config_sha256"] != sha256(CFG) or any(sha256(root / k) != v for k, v in info["inputs"].items()):
        raise ValueError("Pool configuration changed")
    return info


def block_data(old, output, number):
    info = verify_pool(output)
    plan = read_jsonl(output / "plan.jsonl")
    rows = [row for row in plan if row["block"] == number]
    config = load_json(CFG)
    if len(rows) != (12 if info["smoke"] else sum(config["block_images"].values())):
        raise ValueError(number)
    hashes = set(load_json(output / "excluded.json"))
    for previous in range(1, number):
        hashes.update(r["image_sha256"] for r in read_jsonl(output / str(previous) / "manifest.jsonl"))
    directory = output / str(number)
    if (directory / "data.json").exists():
        raise ValueError("Block already finalized")
    inputs = load_json(old / "stage2-coco-llava/inputs.json")
    with ZipFile(inputs["image_archives"]["train2014"]["path"]) as archive:
        inventory = materialize_images(directory, {"pool": rows}, archive, None)
    for row in rows:
        row["image_sha256"] = inventory[row["image"]]["sha256"]
    validate(rows, set(), hashes)
    save_json(directory / "images.json", inventory)
    atomic_write(directory / "manifest.jsonl", jsonl(rows))
    save_json(directory / "data.json", dict(block=number, pool_sha256=sha256(output / "pool.json"),
              manifest_sha256=sha256(directory / "manifest.jsonl"), inventory_sha256=sha256(directory / "images.json")))
    print("Verified block", number, len(rows), sha256(directory / "manifest.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("old", "previous", "revis", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--block", type=int)
    args = parser.parse_args()
    if args.block is None:
        prepare(args.old, args.revis, args.previous, args.output, load_json(CFG), args.smoke)
    else:
        block_data(args.old, args.output, args.block)
