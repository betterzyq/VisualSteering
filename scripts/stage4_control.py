"""Score and audit a single decoder state before any model writeback."""

from dataclasses import asdict
import math

import torch
import torch.nn.functional as F

from visual_solver import audit_writeback, solve_visual_protection


STRICT = ("image-strict", "mismatch-strict", "random-strict")
MINIMUM = ("unprotected-min", *STRICT)
METHODS = ("baseline", "revis-formula", *MINIMUM, "affine-fixed")


def project_length(basis, delta):
    return (basis.mT @ delta.double()).norm().item()


def intervene(h, w, v, theta, tau, rho, current, selected, method, config, enabled=True, *, epsilon_v=None):
    before = torch.dot(w.double(), h.double()).item() - theta
    risk = -F.cosine_similarity(h.float(), v.float(), dim=0).item()
    is_revis = method == "revis-formula"
    budget = None if is_revis or method == "baseline" else rho
    cap = (0.0 if epsilon_v is None else epsilon_v) if method in STRICT else math.inf
    triggered = risk > tau if is_revis else before < 0
    eligible = enabled and method != "baseline" and triggered
    record = {
        "status": "baseline" if method == "baseline" else ("disabled" if not enabled else "safe"),
        "candidate_trigger": eligible,
        "actual_trigger": False,
        "theta": theta,
        "tau": tau,
        "rho": budget,
        "epsilon_v": cap if math.isfinite(cap) else None,
        "hidden_norm": h.double().norm().item(),
        "B_before": before,
        "B_after": before,
        "B_change": 0.0,
        "risk_before": risk,
        "risk_after": risk,
        "required_norm": None,
        "actual_norm": 0.0,
        "visual_projection_change": 0.0,
        "current_image_projection_change": 0.0,
    }
    if not eligible:
        return h, record

    if method in MINIMUM:
        delta, plan = solve_visual_protection(h, w, theta, selected, cap, rho)
        record.update(status=plan.status, required_norm=plan.required_norm, plan=asdict(plan))
        if plan.status != "applied":
            return h, record
        candidate = (h.double() + delta).to(h.dtype)
    elif is_revis:
        delta = config["revis_alpha"] * v.float()
        candidate = (h.float() + delta).to(h.dtype)
    else:
        delta = config["affine_fixed_step"] * w.double()
        candidate = (h.double() + delta).to(h.dtype)
        if delta.norm().item() > rho:
            record.update(status="total_unreachable", planned_norm=delta.norm().item())
            return h, record

    audit = audit_writeback(
        h, candidate, w, theta, selected, cap,
        budget if budget is not None else torch.finfo(torch.float64).max,
    )
    displacement = candidate.double() - h.double()
    record.update(
        planned_norm=delta.double().norm().item(),
        planned_current_image_projection=project_length(current, delta),
        attempted_current_image_projection=project_length(current, displacement) if audit.finite else None,
        writeback=asdict(audit),
    )
    reasons = []
    if not audit.finite:
        reasons.append("nonfinite")
    elif not audit.total_budget_met:
        reasons.append("total_budget")
    if audit.finite and not audit.visual_budget_met:
        reasons.append("visual_budget")
    if audit.finite and method in MINIMUM and not audit.boundary_met:
        reasons.append("boundary")
    if reasons:
        record.update(status="writeback_rejected", rejection_reasons=reasons)
        return h, record
    if not audit.actual_norm:
        record.update(status="rounded_to_zero")
        return h, record

    record.update(
        status="applied",
        actual_trigger=True,
        B_after=audit.score_after,
        B_change=audit.score_after - before,
        risk_after=-F.cosine_similarity(candidate.float(), v.float(), dim=0).item(),
        actual_norm=audit.actual_norm,
        visual_projection_change=audit.visual_change,
        current_image_projection_change=record["attempted_current_image_projection"],
    )
    return candidate, record
