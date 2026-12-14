"""Run the original HulluEdit engine with its own otherwise identical disabled control."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, fields
import fcntl
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from PIL import Image
import yaml

from check_stage0 import ROOT, git, sha256
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json


def save_fixed(path, value):
    if path.is_file() and load_json(path) != value:
        raise ValueError(f"The original native run parameters changed: {path}")
    save_json(path, value)


def measure_with_edit_disabled(engine, prompt, image, tokens):
    from unittest.mock import patch

    def identity(h, _evidence, _prior):
        zero = h.new_zeros(())
        return SimpleNamespace(h_edited=h, vcr=zero, pcr=zero, gate=zero)

    with ExitStack() as handle:
        handle.enter_context(patch.object(engine.steerer, "compute_evidence_subspace", return_value=None))
        handle.enter_context(patch.object(engine.steerer, "compute_anti_prior_subspace", return_value=None))
        handle.enter_context(patch.object(engine.steerer, "edit_text_hidden", side_effect=identity))
        return engine.generate(prompt, image, max_new_tokens=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hulluedit-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--native-smoke", action="store_true")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    repo, model, stage2, run = (path.resolve() for path in (
        args.hulluedit_dir, args.model_dir, args.stage2_dir, args.run_dir,
    ))
    config = load_json(ROOT / "configs/stage6.json")
    frozen = load_json(ROOT / "configs/stage5-frozen.json")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if commit != config["external"]["hulluedit_commit"] or status:
        raise ValueError("The HulluEdit checkout differs from the pinned clean source.")
    src = stage2 / "manifests/coco_pope_adversarial.json"
    inventory = load_json(stage2 / "images.json")
    if sha256(src) != frozen["formal_manifests"]["adversarial"]["sha256"]:
        raise ValueError("The locked POPE Adversarial input changed.")
    questions = read_jsonl(src)
    if args.native_smoke:
        questions = questions[:8]
    run.mkdir(parents=True, exist_ok=True)

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    from hulluedit.engines.llava7b import EngineConfig, LLaVAHullueditEngine
    from hulluedit.steer import HullueditConfig

    if not Path(transformers.__file__).resolve().is_relative_to(repo / "transformers"):
        raise RuntimeError("HulluEdit must use the vendored Transformers package from its checkout.")

    cfg_path = repo / "configs/pope_llava_run.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    editor = HullueditConfig(**{field.name: cfg[field.name] for field in fields(HullueditConfig) if field.name in cfg})
    generation = {"max_new_tokens": cfg["max_new_tokens"], "top_p": cfg["top_p"],
                  "temperature": cfg["temperature"], "precision": cfg["precision"]}
    if not args.native_smoke:
        generation = {"max_new_tokens": frozen["formal_popegenerative_max_new_tokens"],
                      "top_p": 1.0, "temperature": 0.0, "precision": "fp16"}
    engine_conf = EngineConfig(model_name=str(model), anchor_layer=cfg["anchor_layer"], **generation)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weight_digests_path = run / "native-model-digests.json"
        files = sorted(file for file in model.iterdir() if file.suffix in {".bin", ".json", ".model", ".safetensors"})
        stats = {file.name: [file.stat().st_size, file.stat().st_mtime_ns] for file in files}
        if weight_digests_path.is_file():
            weights = load_json(weight_digests_path)
            if weights["stats"] != stats:
                raise ValueError("The original LLaVA model changed after hashing.")
        else:
            weights = {"stats": stats, "sha256": {file.name: sha256(file) for file in files}}
            save_json(weight_digests_path, weights)
        engine = LLaVAHullueditEngine(engine_conf, editor, device="cuda")
        save_fixed(run / "protocol.json", {
            "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "hulluedit_commit": commit, "steer_sha256": sha256(repo / "hulluedit/steer.py"),
            "engine_sha256": sha256(repo / "hulluedit/engines/llava7b.py"),
            "native_config_sha256": sha256(cfg_path), "engine": asdict(engine_conf), "editor": asdict(editor),
            "model_weights_sha256": weights["sha256"], "model_dtype": str(engine.model.dtype),
            "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "transformers_source": transformers.__file__,
            "prompt": "USER: <image>\\n{question}\\nASSISTANT:", "pope_manifest_sha256": sha256(src),
            "native_smoke": args.native_smoke, "expected_rows_per_method": len(questions),
        })
        methods = ("hulluedit-repo",) if args.native_smoke else ("hulluedit-repo", "native-llava-original")
        for method in methods:
            results = []
            for i, item in enumerate(questions, 1):
                img = "val2014/" + item["image"]
                answer_path = run / method / "cases" / f"{item['question_id']}.json"
                case = load_json(answer_path) if answer_path.is_file() else None
                if case is not None and case["input"] != item:
                    raise ValueError(f"A resumed HulluEdit item changed: {answer_path}.")
                if case is None or args.retry_failures and case["status"] != "ok":
                    prompt = f"USER: <image>\n{item['text']}\nASSISTANT:"
                    file = stage2 / "images" / img
                    try:
                        if sha256(file) != inventory[img]["sha256"]:
                            raise ValueError("Image bytes changed.")
                        with Image.open(file) as loaded:
                            image = loaded.convert("RGB")
                        start = perf_counter()
                        if method == "hulluedit-repo":
                            response = engine.generate(prompt, image, max_new_tokens=generation["max_new_tokens"])
                        else:
                            response = measure_with_edit_disabled(engine, prompt, image, generation["max_new_tokens"])
                        case = {"status": "ok", "input": item, "answer": response["text"],
                                "image_sha256": inventory[img]["sha256"], "generated_token_ids": response["tokens"],
                                "certificates": response["certs"], "generation_seconds": perf_counter() - start}
                    except Exception as error:
                        case = {"status": "failed", "input": item, "error": {"type": type(error).__name__, "message": str(error)}}
                    save_json(answer_path, case)
                results.append(case)
                if i % 50 == 0 or i == len(questions):
                    print(f"{method}: {i}/{len(questions)}", flush=True)
            counts = dict(Counter(row["status"] for row in results))
            atomic_write(run / method / "results.jsonl", jsonl(results))
            save_json(run / method / "coverage.json", {"expected": len(questions), "counts": counts})
            if counts != {"ok": len(questions)}:
                raise RuntimeError(f"Incomplete native HulluEdit coverage for {method}: {counts}.")


if __name__ == "__main__":
    main()
