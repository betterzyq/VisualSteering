"""Independent greedy LLaVA trajectories and synchronized stop/content interventions."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from check_stage0 import git, sha256
from run_stage2 import execute_case
from stage1_data import load_json, read_jsonl, save_json, atomic_write, jsonl
from stage5_data import CONFIG as OLD_CONFIG, retain, stage2_artifacts
from stage5_engine import DevelopmentEngine, model_sample
from stage6_external import repo_hook, external_git
from stage9_data import CONFIG

DUAL = {"baseline", "repo", "content", "stop"}


def select(arm, clean, edited, eos):
    if arm in ("stop", "content"):
        stopping, words = (edited, clean) if arm == "stop" else (clean, edited)
        return eos if stopping["best"] == eos else words["non_eos"][0]
    return clean["best"] if arm == "baseline" else edited["best"]


def scores(z, eos, answers, k):
    z = z.float()
    top = z.topk(k)
    filtered = z.clone()
    filtered[eos] = -torch.inf
    two = filtered.topk(2)
    first = filtered.argmax().item()
    runner = next(t for t in two.indices.tolist() if t != first)
    return dict(best=z.argmax().item(), top_ids=top.indices.tolist(), top_logits=top.values.tolist(),
                non_eos=[first, runner], non_eos_logits=two.values.tolist(),
                eos=z[eos].item(), eos_gap=(z[eos]-two.values[0]).item(),
                eos_logodds=(z[eos]-filtered.logsumexp(dim=0)).item(),
                yes=z[answers["yes"]].item(), no=z[answers["no"]].item())


def separate(one, two):
    if one is two or one.get_seq_length() != two.get_seq_length():
        raise RuntimeError("KV branches are not synchronized and separate")
    for field in ("key_cache", "value_cache"):
        a, b = getattr(one, field), getattr(two, field)
        if len(a) != len(b) or any(x.data_ptr() == y.data_ptr() for x, y in zip(a, b)):
            raise RuntimeError("KV storage shared across branches")


class Experiment:
    def __init__(self, source, revis):
        inputs, _, thresholds, directions = stage2_artifacts(source)
        self.cfg = cfg = load_json(CONFIG)
        self.old = load_json(OLD_CONFIG)
        self.engine = eng = DevelopmentEngine(inputs, thresholds, directions, self.old, None, {})
        self.model = eng.model
        self.eos = self.model.generation_config.eos_token_id
        self.author, author_info = repo_hook(eng, revis)
        self.author.detach()
        if external_git(revis, "status", "--porcelain") or author_info["revis"] != inputs["upstreams"]["REVIS"]:
            raise ValueError("Unexpected author checkout")
        spec = cfg["author"]
        if any(author_info[k] != spec[v] for k, v in (
                ("layer", "block"), ("vector_key", "vector_key"), ("alpha", "alpha"),
                ("tau", "tau"), ("risk_gamma", "gamma"))):
            raise ValueError("Author configuration changed")
        self.layer = self.model.model.language_model.layers[spec["block"]]
        self.vectors = {
            "relative": self.author.v_vis.float(),
            "recomputed": directions["visual"][spec["block"]],
            "random": torch.randn(eng.width, generator=torch.Generator().manual_seed(cfg["seed"])),
        }
        self.vectors = {k: F.normalize(x.flatten().float(), dim=0).to(self.model.device)
                        for k, x in self.vectors.items()}
        self.meta = dict(model=inputs["model"], author=author_info, formula_layer=thresholds["selected_layer"],
                         formula_tau=eng.tau, formula_alpha=self.old["revis_alpha"],
                         directions_sha256=thresholds["direction_sha256"], eos=self.eos,
                         device=torch.cuda.get_device_name(), torch=str(torch.__version__))

    def hook(self, arm, evidence):
        def update(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            h = hidden[0, -1]
            if arm == "formula":
                risk = -F.cosine_similarity(h.float(), self.engine.v, dim=0)
                gate = risk > self.engine.tau
                candidate = (h.float() + self.old["revis_alpha"] * self.engine.v).to(h.dtype)
                y = torch.where(gate, candidate, h)
                count = gate.int().item()
            else:
                mask = self.author._compute_risk(hidden) > self.author.tau_low
                gate = mask[0, -1]
                count = int(mask.sum().item()) if arm == "repo" else int(gate.item())
                if arm in ("repo", "last"):
                    edited = self.author.hook_fn(module, args, hidden)
                    y = edited[0, -1]
                elif arm == "off":
                    count, y = 0, h
                else:
                    delta = self.vectors[arm] * (self.cfg["relative_step"] * h.float().norm())
                    y = torch.where(gate, (h.float() + delta).to(h.dtype), h)
            evidence.update(last_gate=bool(gate.item()), selected=count,
                            last_relative=((y.float()-h.float()).norm()/h.float().norm()).item())
            if arm != "repo":
                edited = hidden.clone()
                edited[0, -1] = y
            return (edited, *output[1:]) if isinstance(output, tuple) else edited
        layer = self.engine.layer if arm == "formula" else self.layer
        return layer.register_forward_hook(update)

    def forward(self, batch, token, cache, arm):
        start = cache.get_seq_length()
        ids = batch.input_ids if not start else torch.tensor([[token]], device=self.model.device)
        end = start + ids.shape[1]
        evidence = {}
        with self.hook(arm, evidence) if arm else nullcontext():
            out = self.model(input_ids=ids, attention_mask=torch.ones((1, end), dtype=torch.long, device=ids.device),
                             pixel_values=batch.pixel_values if not start else None,
                             cache_position=torch.arange(start, end, device=ids.device),
                             past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)
        if out.past_key_values is not cache or cache.get_seq_length() != end:
            raise RuntimeError("Incorrect cache update")
        return out.logits[0, -1].float(), evidence

    @torch.inference_mode()
    def generate(self, sample, image, arm, *, forced=None, bias=None, smoke=False):
        safe = model_sample(sample)
        batch, _, meta = self.engine.prepare(safe, image)
        limit = self.cfg["caption_limit" if sample["task"] == "caption" else "qa_limit"]
        a, b = DynamicCache(), DynamicCache()
        steps, ids = [], []
        token = None
        for pos in range(limit if forced is None else len(forced)):
            obs = {}
            if arm in DUAL:
                z, _ = self.forward(batch, token, a, None)
                obs["clean"] = scores(z, self.eos, self.engine.answer_ids, self.cfg["top_k"])
                if smoke:
                    check = [x.clone() for x in (a.key_cache[-1], a.value_cache[-1])]
            route = "repo" if arm in DUAL else None if bias is not None else arm
            z, obs["hook"] = self.forward(batch, token, b, route)
            if bias is not None:
                z[self.eos] += bias
            if arm in DUAL and (smoke or pos == 0 or pos == limit-1):
                separate(a, b)
                if smoke and not all(torch.equal(x, y) for x, y in zip(check, (a.key_cache[-1], a.value_cache[-1]))):
                    raise RuntimeError("Edited path polluted clean cache")
            obs["edited"] = scores(z, self.eos, self.engine.answer_ids, self.cfg["top_k"])
            decision = select(arm, obs.get("clean"), obs["edited"], self.eos)
            token = decision if forced is None else forced[pos]
            ids.append(token)
            steps.append({**obs, "chosen": token, "policy_token": decision})
            if token == self.eos:
                break
        return dict(id=sample["id"], image_id=sample["image_id"], arm=arm,
                    prompt_sha256=meta["prompt_ids_sha256"], pixels_sha256=meta["pixel_tensor_sha256"],
                    generated_token_ids=ids, answer=self.engine.processor.decode(ids, skip_special_tokens=True).strip(),
                    steps=steps, forced=forced is not None, bias=bias)


def smoke_checks(exp, row, image):
    safe = model_sample(row)
    results = {}
    for name in ("baseline", "repo"):
        if name == "repo":
            exp.author.attach(exp.layer)
        try:
            hf = exp.engine.generate(safe, image, "baseline", bare=True,
                                     max_tokens=exp.cfg["caption_limit"])[0]["generated_token_ids"]
        finally:
            if name == "repo":
                exp.author.detach()
        run = exp.generate(row, image, name, smoke=True)
        if run["generated_token_ids"] != hf:
            raise RuntimeError(f"{name} differs from HF greedy on {row['id']}")
        results[name] = hf
    off = exp.generate(row, image, "off")
    if off["generated_token_ids"] != results["baseline"]:
        raise RuntimeError("Hook disabled changed greedy choices")
    return dict(id=row["id"], lengths={k: len(v) for k, v in results.items()}, matched=True)


def suite_arms(cfg, suite):
    return cfg[{"pairs": "pair_arms", "caption": "caption_arms"}[suite]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "revis", "data", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--suite", choices=("caption", "pairs"), default="caption")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--biases", type=Path)
    args = parser.parse_args()
    folder = args.output
    cfg = load_json(CONFIG)
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    info = load_json(args.data / "data.json")
    if (info["smoke"] or info["dirty"] or sha256(CONFIG) != info["config_sha256"]
            or sha256(args.data / "manifest.jsonl") != info["manifest_sha256"]
            or sha256(args.data / "images.json") != info["inventory_sha256"]):
        raise ValueError("Use the clean, frozen Stage 9 manifest")
    samples = [r for r in read_jsonl(args.data / "manifest.jsonl") if r["split"] == args.suite]
    inventory = load_json(args.data / "images.json")
    exp = Experiment(args.source, args.revis)
    biases = load_json(args.biases)["biases"] if args.biases else {}
    protocol = dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                    data=info, environment=exp.meta, config=cfg, smoke=args.smoke, biases=biases)
    if not args.smoke and protocol["dirty"]:
        raise ValueError("Use a clean checkout")
    protocol_dir = folder / "pairs" if args.suite == "pairs" else folder
    retain(protocol_dir / "protocol.json", json.dumps(protocol, sort_keys=True, indent=2)+"\n")
    if args.smoke:
        if args.suite != "caption":
            raise ValueError("Smoke uses caption prompts")
        results = []
        for row in samples[:cfg["smoke"]]:
            item = execute_case(args.data, inventory, row, lambda r, im: smoke_checks(exp, r, im))
            if item["status"] != "ok":
                raise RuntimeError(item["error"])
            results.append(item)
            print(item["id"], item["lengths"], flush=True)
        save_json(folder / "passed.json", results)
        return
    names = args.arms or suite_arms(cfg, args.suite)
    for name in names:
        forced = name.startswith("fixed-")
        arm = name.removeprefix("fixed-")
        if arm not in suite_arms(cfg, args.suite) and arm not in biases:
            raise ValueError(arm)
        directory = folder / args.suite / name
        records = []
        for j, row in enumerate(samples, 1):
            case = directory / "cases" / f"{row['image_id']}.json"
            if case.exists():
                result = load_json(case)
            else:
                tokens = None
                if forced:
                    tokens = load_json(directory.parent / "baseline/cases" / case.name)["generated_token_ids"]
                result = execute_case(args.data, inventory, row, lambda r, im: exp.generate(
                    r, im, arm, forced=tokens, bias=biases.get(arm)))
                if result["status"] != "ok":
                    save_json(directory / "last-failure.json", result)
                    raise RuntimeError(result["error"])
                save_json(case, result)
            if (result["arm"] != arm or result["forced"] != forced or result["status"] != "ok"
                    or any(result[k] != v for k, v in row.items())):
                raise ValueError(case)
            records.append(result)
            if j % 10 == 0:
                print(args.suite, name, j, "/", len(samples), flush=True)
        atomic_write(directory / "results.jsonl", jsonl(records))
        save_json(directory / "coverage.json", {"rows": len(records), "sha256": sha256(directory / "results.jsonl")})


if __name__ == "__main__":
    main()
