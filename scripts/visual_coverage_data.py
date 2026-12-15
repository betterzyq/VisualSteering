"""Reconstruct prefix identities on CPU, then extract only frozen LLaVA vision features."""
import argparse
from pathlib import Path
import json
from time import perf_counter
import subprocess

import numpy as np
from recall_prefix import ROOT, CONFIG, cache_row, inputs, check, read, lines, sha

CONFIG_FILE = ROOT/"configs/visual-coverage.json"
CFG = read(CONFIG_FILE)
STAGE = Path("outputs/visualsteering-v2/stage10")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)
        f.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def cut(row, n):
    return next((p for p in row["ends"] if p["x"][1] >= n), row["base"])


def verify_row(manifest, trace, old, new):
    check(all(manifest[k] == trace[k] for k in ("image_id", "component", "split")), "image order")
    check(old == new, f"Cache mismatch {manifest['image_id']}")


def authorize(root, split):
    if split != "fit":
        result = read(root/"oof/decision.json")
        check(result["advance"] and result["config"] == sha(CONFIG_FILE), "OOF screening failed")
    if split == "validation":
        check(read(root/"calibration/lock.json")["feasible"], "No feasible calibration")


def prepare(d, root, split):
    traces, vocab, tok, chair = inputs(d)
    old = d/"outputs/recall-budget-stop"/(split+".json")
    pins = {k: h for h, k in (line.split() for line in (ROOT/"docs/recall-budget-stop/SHA256SUMS").read_text().splitlines())}
    check(sha(old) == pins[old.name], old)
    cached = read(old)
    order = [m for i in range(1, 6) for m in lines(d/STAGE/str(i)/"manifest.jsonl") if m["split"] == split]
    selected = [r for r in traces if r[0]["split"] == split]
    names = sorted(set(chair.inverse_synonym_dict.values()))
    check(len(names) == 80 and len(order) == len(cached) == len(selected) == CFG["n"][split], split)
    rows = []
    for m, prior, (trace, cap, label) in zip(order, cached, selected):
        current = cache_row(m, cap, label, tok, chair, vocab, read(CONFIG))
        verify_row(m, trace, prior, current)
        file = STAGE/str(m["block"])/"images"/m["image"]
        check(sha(d/file) == m["image_sha256"], file)
        u, v = cut(current, 4), cut(current, 5)
        has4 = u.get("x", [0, 0])[1] == 4
        ids = cap["ids"][:u["t"]] if has4 else []
        mentions = chair.caption_to_words(tok.decode(ids).strip())[1] if has4 else []
        seen = set(mentions)
        truth = set(label["instances"])
        if has4:
            check(len(seen & truth) == u["T"] and len(mentions) == u["N"], "M4")
        check(u["t"] <= v["t"] and u["T"] <= v["T"] and truth <= set(names), "prefix")
        rows.append(dict(image_id=m["image_id"], component=m["component"], file=str(file),
                         digest=m["image_sha256"], base=current["base"], four=u, five=v,
                         has4=has4, text=u["x"][:7] if has4 else [0]*7,
                         mentioned=[int(c in seen) for c in names], y=[int(c in truth) for c in names]))
    folder = root/split
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/"rows.json", rows)
    info = dict(n=len(rows), components=len({r["component"] for r in rows}), split=split,
                has4=sum(r["has4"] for r in rows), eligible=sum(r["four"]["t"] < r["five"]["t"] for r in rows),
                cache=sha(old), config=sha(CONFIG_FILE), rows=sha(folder/"rows.json"), commit=git("rev-parse","HEAD"))
    save(folder/"data.json", info)
    print(info)


def load_rows(root, split):
    folder = root/split
    info = read(folder/"data.json")
    path = folder/"rows.json"
    check(info["config"] == sha(CONFIG_FILE) and sha(path) == info["rows"], "inputs")
    return read(path)


def tower_keys(weights):
    return {k[len("vision_tower."):]: k for k in weights if k.startswith("vision_tower.")}


def load_tower(d):
    import torch
    from safetensors import safe_open
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel
    directory = d/"models/llava-1.5-7b-hf"
    for name, expected in CFG["files"].items():
        check(sha(directory/name) == expected, name)
    cfg = CLIPVisionConfig(**read(directory/"config.json")["vision_config"])
    cfg._attn_implementation = "eager"
    proc = CLIPImageProcessor.from_pretrained(str(directory), local_files_only=True)
    weight_map = read(directory/"model.safetensors.index.json")["weight_map"]
    keys = tower_keys(weight_map)
    shards = {weight_map[k] for k in keys.values()}
    check(shards == {"model-00001-of-00003.safetensors"}, "shard")
    model = CLIPVisionModel(cfg).half()
    check(set(model.state_dict()) == set(keys) and len(keys) == 391, "vision-only keys")
    with safe_open(str(directory/next(iter(shards))), framework="pt", device="cpu") as f:
        model.load_state_dict({k: f.get_tensor(name) for k, name in keys.items()}, strict=True)
    return model.requires_grad_(False).eval().cuda(), proc


def pool(x):
    check(tuple(x.shape) == (1, 1+CFG["patches"], CFG["width"]), "vision shape")
    return x[0, 1:].mean(0)


def reserve(path):
    path.touch(exist_ok=False)


def feature(root, row):
    stem = root/"vectors"/str(row["image_id"])
    meta = read(stem.with_suffix(".json"))
    path = stem.with_suffix(".npy")
    check(meta["image"] == row["digest"] and sha(path) == meta["vector"] and
          meta["config"] == sha(CONFIG_FILE) and stem.with_suffix(".claim").exists(), "feature provenance")
    vector = np.load(path, allow_pickle=False)
    check(vector.shape == (CFG["width"],) and vector.dtype == np.float32 and
          np.isfinite(vector).all() and np.linalg.norm(vector) > 0, "vector")
    return vector, meta


def extract(d, root, split, smoke):
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    torch.manual_seed(CFG["seed"])
    folder = root/split
    rows = load_rows(root, split)
    if smoke:
        check(split == "fit", "fit only")
        rows = rows[:CFG["smoke"]]
    else:
        receipt = read(root/"fit/smoke.json")
        check(receipt["n"] == CFG["smoke"] and receipt["new"] == CFG["smoke"], "smoke required")
        if split == "fit":
            for r in rows[:CFG["smoke"]]:
                feature(root, r)
    (root/"vectors").mkdir(exist_ok=True)
    start = perf_counter()
    model, proc = load_tower(d)
    torch.cuda.synchronize()
    setup = perf_counter()-start
    new = 0
    for j, row in enumerate(rows):
        stem = root/"vectors"/str(row["image_id"])
        if not stem.with_suffix(".json").exists():
            path = d/row["file"]
            check(sha(path) == row["digest"], path)
            t = perf_counter()
            with Image.open(path) as image:
                pixels = proc(images=image.convert("RGB"), return_tensors="pt").pixel_values
            check(tuple(pixels.shape) == (1, 3, 336, 336), "pixels")
            pixels = pixels.to("cuda", dtype=torch.float16)
            torch.cuda.synchronize()
            prep = perf_counter()-t
            reserve(stem.with_suffix(".claim"))
            t = perf_counter()
            with torch.inference_mode():
                states = model(pixel_values=pixels, output_hidden_states=True).hidden_states
                vector = pool(states[CFG["layer"]].float()).cpu().numpy()
                del states
            elapsed = perf_counter()-t
            out = stem.with_suffix(".npy")
            with out.open("xb") as stream:
                np.save(stream, vector, allow_pickle=False)
            save(stem.with_suffix(".json"), dict(image=row["digest"], vector=sha(out), config=sha(CONFIG_FILE),
                                                 prep_ms=prep*1000, tower_ms=elapsed*1000))
            new += 1
        feature(root, row)
        if (j+1) % 100 == 0:
            print(split, j+1, flush=True)
    features = [feature(root, r) for r in rows]
    mat = np.stack([v for v, _ in features])
    check(len(np.unique(mat, axis=0)) == len(rows), "duplicate vector")
    info = dict(n=len(rows), new=new, shape=list(mat.shape), dtype=str(mat.dtype), bytes=mat.nbytes,
                setup_s=setup, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                reserved_MiB=torch.cuda.max_memory_reserved()/2**20, device=torch.cuda.get_device_name(),
                commit=git("rev-parse","HEAD"), rows=sha(folder/"rows.json"), config=sha(CONFIG_FILE),
                **{k:float(np.mean([m[k] for _, m in features])) for k in ("prep_ms", "tower_ms")})
    save(folder/("smoke.json" if smoke else "extraction.json"), info)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "smoke", "extract"])
    parser.add_argument("split", choices=list(CFG["n"]))
    parser.add_argument("--data", type=Path, default=Path("/root/autodl-tmp"))
    args = parser.parse_args()
    root = args.data/"outputs/visual-coverage-stop"
    check(not git("status", "--porcelain"), "Clean checkout required")
    git("merge-base", "--is-ancestor", CFG["base"], "HEAD")
    authorize(root, args.split)
    if args.mode == "prepare":
        prepare(args.data, root, args.split)
    else:
        extract(args.data, root, args.split, args.mode == "smoke")
