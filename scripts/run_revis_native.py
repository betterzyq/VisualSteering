"""Run the pinned REVIS entry point for LLaVA POPE using its original inference loop."""

import argparse
import ast
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

import torch

from check_stage0 import git, sha256
from stage1_data import SUBSETS, load_inputs, read_jsonl, save_json


NON_POPE_IMPORTS = {
    "qwen_vl_utils",
    "steering_utils.vector_calculator",
    "utils.mme",
    "utils.mmvet_ori",
    "utils.chair",
    "utils.text_halu",
    "utils.mmhal_bench",
}


def external_git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def verify_upstream(directory, inputs):
    revision = external_git(directory, "rev-parse", "HEAD")
    if revision != inputs["upstreams"]["REVIS"] or external_git(directory, "status", "--porcelain"):
        raise ValueError("REVIS must be the clean pinned checkout.")
    vector = directory / "vector/llava15_none_image.pt"
    if sha256(vector) != inputs["config"]["vector_sha256"]:
        raise ValueError("REVIS vector digest mismatch.")
    return vector


def load_layer_symbols(directory):
    # Loading this leaf directly avoids the package initializer importing the extraction stack.
    path = directory / "steering_utils/llm_layers.py"
    namespace = {"__file__": str(path), "__name__": "revis_llm_layers"}
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    return namespace


def raw_preflight(entry, result_dir):
    executed = subprocess.run(
        [sys.executable, "-B", str(entry), "run", "--help"],
        cwd=entry.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    save_json(result_dir / "unadapted-help.json", {
        "command": executed.args,
        "returncode": executed.returncode,
        "stdout": executed.stdout,
        "stderr": executed.stderr,
    })


def run_pope_entry(entry, argv, result):
    symbols = load_layer_symbols(entry.parent)
    namespace = {"__file__": str(entry), "__name__": "__main__"}
    tree = ast.parse(entry.read_bytes(), filename=str(entry))
    entry_guard = tree.body.pop()
    if not isinstance(entry_guard, ast.If) or ast.unparse(entry_guard.test) != "__name__ == '__main__'":
        raise ValueError("The pinned REVIS entry-point guard is absent.")
    skipped = NON_POPE_IMPORTS | {"steering_utils.llm_layers"}
    result["omitted_imports"] = [
        node.module for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module in skipped
    ]
    tree.body = [
        node for node in tree.body
        if not isinstance(node, ast.ImportFrom) or node.module not in skipped
    ]
    namespace.update({
        "get_llm_layers_module": symbols["get_llm_layers_module"],
        "MADRSteeringHook_visual_only": symbols["MADRSteeringHook_visual_only"],
    })
    exec(compile(tree, str(entry), "exec"), namespace)
    load_model = namespace["load_model_generic"]

    def observe_model(args):
        model, processor = load_model(args)
        generate = model.generate
        layers = symbols["get_llm_layers_module"](model)
        result["effective"] = {
            "model_class": type(model).__name__,
            "device": str(model.device),
            "dtype": str(model.dtype),
            "attention": model.config.text_config._attn_implementation,
            "processor": type(processor).__name__,
            "image_processor": type(processor.image_processor).__name__,
            "tokenizer": type(processor.tokenizer).__name__,
            "layer_class": type(layers[int(args.vis_layers)]).__name__,
            "decoder_blocks": len(layers),
            "prompt_suffix": " Please answer yes or no.",
        }

        def observe_generate(*pos, **kw):
            if "generation" not in result["effective"]:
                result["effective"]["generation"] = {
                    "max_new_tokens": kw["max_new_tokens"],
                    "do_sample": kw["do_sample"],
                    "num_beams": model.generation_config.num_beams,
                    "use_cache": model.generation_config.use_cache,
                    "eos_token_id": model.generation_config.eos_token_id,
                    "input_dtype": str(kw["pixel_values"].dtype),
                    "pixel_values_shape": list(kw["pixel_values"].shape),
                    "image_positions": int(
                        (kw["input_ids"] == model.config.image_token_index).sum().item()
                    ),
                }
            return generate(*pos, **kw)

        model.generate = observe_generate
        return model, processor

    namespace["load_model_generic"] = observe_model
    with patch.object(sys, "argv", argv):
        exec(compile(ast.Module(body=[entry_guard], type_ignores=[]), str(entry), "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--revis-dir", required=True, type=Path)
    parser.add_argument("--method", choices=("baseline", "revis"), required=True)
    args = parser.parse_args()
    inputs, manifest = load_inputs(args.run_dir)
    revis = args.revis_dir.resolve()
    vector = verify_upstream(revis, inputs)
    config = inputs["config"]
    manifests = (args.run_dir / "native-manifests").resolve()
    for subset in SUBSETS:
        if sha256(manifests / f"coco_pope_{subset}.json") != inputs["native_manifest_sha256"][subset]:
            raise ValueError(f"Native {subset} manifest changed after preparation.")

    directory = (args.run_dir / f"native-{args.method}").resolve()
    directory.mkdir()
    entry = revis / "main_all_visual_only.py"
    argv = [
        str(entry), "run", "--benchmark", "pope", "--model_path", inputs["model_dir"],
        "--vector_file", str(vector) if args.method == "revis" else "none",
        "--results_dir", str(directory), "--question_dir", str(manifests),
        "--gt_dir", str(manifests), "--image_folder", inputs["image_dir"],
        "--vis_layers", str(config["layer"]), "--alpha_visual", str(config["alpha"]),
        "--tau_low", str(config["tau"]), "--risk_gamma", str(config["risk_gamma"]),
    ]
    result = {
        "status": "failed",
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "argv": argv,
        "launcher": sys.argv,
        "method": args.method,
        "model": inputs["model"],
        "upstreams": inputs["upstreams"],
        "config_sha256": inputs["config_sha256"],
        "manifest_sha256": inputs["manifest_sha256"],
        "native_manifest_sha256": inputs["native_manifest_sha256"],
        "layer_convention": "zero-based decoder block",
        "vector_layer_key": config["layer"] + 1 if args.method == "revis" else None,
        "seed": config["seed"],
        "python": platform.python_version(),
        "transformers": version("transformers"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "expected": len(manifest),
    }
    try:
        raw_preflight(entry, directory)
        torch.manual_seed(config["seed"])
        run_pope_entry(entry, argv, result)
        files = sorted(directory.glob("pope/*/pope_*.jsonl"))
        actual = {
            (file.stem.removeprefix("pope_"), row["question_id"]): row["text"]
            for file in files for row in read_jsonl(file)
        }
        expected = {(row["subset"], row["question_id"]) for row in manifest}
        result["completed"] = len(expected & actual.keys())
        result["failed_questions"] = [
            {"subset": subset, "question_id": qid, "message": text}
            for (subset, qid), text in actual.items() if text.startswith("Error")
        ]
        if expected != actual.keys() or result["failed_questions"]:
            raise RuntimeError("Original REVIS loop did not generate every expected answer.")
        result["status"] = "passed"
        print(f"{directory}: completed {result['completed']}/{result['expected']}")
    except Exception as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        save_json(directory / "run.json", result)


if __name__ == "__main__":
    main()
