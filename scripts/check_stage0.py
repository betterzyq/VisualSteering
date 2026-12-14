"""Check the pinned Stage 0 environment and generate one answer on CUDA."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage0.json")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pope-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Skip model inference.")
    return parser.parse_args()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_shards(model_dir, specification):
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(specification):
        raise ValueError("The checkpoint index does not name the pinned set of shards.")
    verified = {}
    for name, expected in specification.items():
        path = model_dir / name
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f"Checkpoint digest mismatch for {name}: {digest}")
        verified[name] = {"sha256": digest, "bytes": path.stat().st_size}
    return verified


def inventory_pope(pope_dir, image_dir, subsets):
    inventory = {}
    manifests = {}
    for subset, expected_digest in subsets.items():
        path = pope_dir / f"coco_pope_{subset}.json"
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_digest:
            raise ValueError(f"POPE manifest digest mismatch for {path}: {digest}")
        rows = [json.loads(line) for line in data.splitlines()]
        if not rows:
            raise ValueError(f"Empty POPE manifest: {path}")
        images = {row["image"] for row in rows}
        missing = {image for image in images if not (image_dir / image).is_file()}
        inventory[subset] = {
            "file": str(path.resolve()),
            "sha256": digest,
            "questions": len(rows),
            "unique_images": len(images),
            "missing_images": sorted(missing),
            "questions_with_images": sum(row["image"] not in missing for row in rows),
        }
        manifests[subset] = rows
    return inventory, manifests


@torch.inference_mode()
def generate(model_dir, processor, image, prompt, smoke, record):
    from transformers import GenerationConfig, LlavaForConditionalGeneration

    torch.manual_seed(smoke["seed"])
    model = LlavaForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    image_tokens = int((inputs.input_ids == model.config.image_token_index).sum())
    preview = {
        "image_token_id": model.config.image_token_index,
        "image_tokens": image_tokens,
        "pixel_values_shape": list(inputs.pixel_values.shape),
        "prompt_tokens": inputs.input_ids.shape[-1],
    }
    record.update(preview)
    if image_tokens == 0:
        raise ValueError("The processor produced no image token positions.")

    inputs = inputs.to(device="cuda:0", dtype=torch.float16)
    decoder = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=smoke["max_new_tokens"],
        pad_token_id=model.config.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    record["decoding"] = {
        field: getattr(decoder, field)
        for field in (
            "do_sample", "num_beams", "use_cache", "max_new_tokens",
            "pad_token_id", "eos_token_id", "bos_token_id",
        )
    }
    vision_outputs = []

    def observe_vision(_module, _args, output):
        vision_outputs.append(list(output.last_hidden_state.shape))

    hook = model.model.vision_tower.register_forward_hook(observe_vision)
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        output = model.generate(**inputs, generation_config=decoder)
        torch.cuda.synchronize()
    finally:
        hook.remove()
    generated = output[0, preview["prompt_tokens"]:].tolist()
    record.update(
        vision_output_shapes=vision_outputs,
        generated_token_ids=generated,
        answer=processor.decode(generated, skip_special_tokens=True).strip(),
        generation_seconds=perf_counter() - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    if len(vision_outputs) != 1 or not generated:
        raise RuntimeError("Expected one vision encoder call and at least one generated token.")


def main():
    args = parse_args()
    from transformers import AutoProcessor

    config = json.loads(args.config.read_text())
    args.run_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config_sha256": sha256(args.config),
        "config": config,
        "command": sys.argv,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "torch", "torchvision", "transformers", "accelerate", "huggingface-hub",
                "tokenizers", "safetensors", "Pillow", "numpy", "sentencepiece", "Jinja2",
            )
        },
        "model_dir": str(args.model_dir.resolve()),
        "image_dir": str(args.image_dir.resolve()),
        "method": "baseline",
        "layer_numbering": "zero-based decoder blocks",
        "dtype": "float16",
        "phase": "pope_inventory",
        "status": "failed",
    }
    try:
        record["pope"], manifests = inventory_pope(
            args.pope_dir, args.image_dir, config["pope_subsets"]
        )
        record["phase"] = "cuda_check"
        properties = torch.cuda.get_device_properties(0)
        cuda_tensor = torch.tensor([1.0, 2.0], device="cuda:0", dtype=torch.float16)
        cuda_result = (cuda_tensor * cuda_tensor).sum().item()
        if cuda_result != 5:
            raise RuntimeError(f"Unexpected CUDA tensor result: {cuda_result}")
        torch.cuda.reset_peak_memory_stats()
        record["device"] = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
            "torch_cuda": torch.version.cuda,
            "tensor_check": cuda_result,
        }
        record["phase"] = "processor_check"
        processor = AutoProcessor.from_pretrained(
            args.model_dir, local_files_only=True, use_fast=False
        )
        record["processor"] = {
            "class": type(processor).__name__,
            "image_processor": type(processor.image_processor).__name__,
            "tokenizer": type(processor.tokenizer).__name__,
        }
        record["phase"] = "checkpoint_check"
        record["shards"] = verify_shards(args.model_dir, config["model"]["shards"])
        if not args.check_only:
            record["phase"] = "smoke_inference"
            smoke = config["smoke"]
            row = manifests[smoke["subset"]][smoke["row_index"]]
            question = f"{row['text']} {smoke['instruction']}"
            conversation = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }]
            prompt = processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            image_path = args.image_dir / row["image"]
            record.update(sample=row, prompt=prompt, image_sha256=sha256(image_path))
            with Image.open(image_path) as image:
                generate(args.model_dir, processor, image.convert("RGB"), prompt, smoke, record)
        record.update(phase="complete", status="passed")
    except Exception as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        (args.run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(args.run_dir / "run.json")


if __name__ == "__main__":
    main()
