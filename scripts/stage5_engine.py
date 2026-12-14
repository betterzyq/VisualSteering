"""Reuse Stage 4 hooks with a shared relative budget and nested evidence ranks."""

import torch

from stage4_control import STRICT, intervene
from stage4_llava import EvidenceExperiment


def model_sample(sample):
    """Pass image identity and prompt to the controller, without evaluation metadata."""
    return {key: sample[key] for key in ("id", "image", "image_id", "image_sha256", "task", "text")}


def answer_token_ids(processor):
    ids = {}
    for word in ("Yes", "No"):
        token = processor.tokenizer.encode(word, add_special_tokens=False)
        if len(token) != 1 or processor.tokenizer.decode(token).strip().casefold() != word.casefold():
            raise RuntimeError(f"{word} is not a verified canonical single-token answer.")
        ids[word.lower()] = token[0]
    return ids


class DevelopmentEngine(EvidenceExperiment):
    def __init__(self, inputs, boundary, directions, config, directory, mapping):
        super().__init__(inputs, boundary, directions, config, directory, mapping)
        self.answer_ids = answer_token_ids(self.processor)
        self.profile = {
            "rank": config["initial_rank"], "rho_ratio": config["rho_ratios"][0],
            "epsilon_ratio": config["epsilon_ratios"][0],
        }

    def evaluate_state(self, h, sample, current, method, *, theta=None, rho=None, enabled=True):
        basis, source = self.selected_basis(method, sample["image"], current)
        r = self.profile["rank"]
        if not 0 < r <= basis.shape[1]:
            raise ValueError("The requested evidence rank exceeds the cached nested basis.")
        if rho is None:
            rho = self.profile["rho_ratio"] * h.double().norm().item()
        eps = self.profile["epsilon_ratio"] * rho if method in STRICT else None
        written, step = intervene(
            h, self.w, self.v, self.theta if theta is None else theta, self.tau, rho,
            current[0][:, :r], basis[:, :r], method, self.config,
            enabled=enabled, epsilon_v=eps,
        )
        step.update(image_basis_id=current[1]["id"], constraint_basis_id=source["id"], basis_rank=r)
        return written, step

    def set_gate(self, artifact):
        w = artifact["w"].to(self.model.device, dtype=torch.float64)
        if w.shape != self.w.shape or not torch.isfinite(w).all().item() or abs(w.norm().item() - 1) > 1e-6:
            raise ValueError("Invalid frozen affine gate.")
        self.w, self.theta = w, float(artifact["theta"])

    def run_sample(self, sample, image, method, capture=False):
        out, h, logits = self.generate(
            model_sample(sample), image, method, capture=capture, audit=sample["task"] == "qa"
        )
        if logits is not None:
            out["yes_no_logit_margin"] = (
                logits[self.answer_ids["yes"]] - logits[self.answer_ids["no"]]
            ).item()
        return out, h
