"""Minimum-norm affine correction with an optional visual projection budget."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

import torch
from torch import Tensor


_GEOMETRY_RTOL = 1e-12
_BASIS_ATOL = 1e-5
_MIN_DIRECTION_NORM = 1e-12
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

Status = Literal[
    "safe", "applied", "invalid_direction", "visual_unreachable",
    "total_unreachable", "numerical_failure",
]


@dataclass(frozen=True)
class CorrectionDiagnostics:
    status: Status
    score_before: float
    score_after: float
    gap: float
    required_norm: float | None
    actual_norm: float
    visual_change: float
    direction_norm: float | None
    parallel_norm: float | None
    perpendicular_norm: float | None


@dataclass(frozen=True)
class WritebackDiagnostics:
    score_before: float
    score_after: float | None
    actual_norm: float | None
    visual_change: float | None
    boundary_met: bool
    total_budget_met: bool
    visual_budget_met: bool
    finite: bool


def _scalar(value, name: str, *, allow_positive_inf: bool = False) -> float:
    if isinstance(value, Tensor):
        if value.ndim != 0:
            raise ValueError(f"{name} must be a scalar.")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real scalar.")
    number = float(value)
    if not math.isfinite(number) and not (allow_positive_inf and number == math.inf):
        raise ValueError(f"{name} must be finite.")
    return number


def _float_tensor(value, name: str) -> None:
    if not isinstance(value, Tensor) or value.layout != torch.strided or value.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must be a dense, real floating-point tensor.")


def _geometry(h, w, theta, U, epsilon_v, rho):
    for tensor, name in ((h, "h"), (w, "w"), (U, "U")):
        _float_tensor(tensor, name)
    if h.ndim != 1 or h.numel() == 0 or w.shape != h.shape:
        raise ValueError("h and w must have the same nonempty vector shape.")
    if U.ndim != 2 or U.shape[0] != h.numel() or U.shape[1] > h.numel():
        raise ValueError("U must have shape (hidden_size, rank) with rank <= hidden_size.")
    if w.device != h.device or U.device != h.device:
        raise ValueError("h, w and U must be on the same device.")
    theta = _scalar(theta, "theta")
    epsilon_v = _scalar(epsilon_v, "epsilon_v", allow_positive_inf=True)
    rho = _scalar(rho, "rho")
    if epsilon_v < 0 or rho < 0:
        raise ValueError("Displacement budgets must be nonnegative L2 lengths.")

    h64, w64, basis = h.double(), w.double(), U.double()
    if not all(torch.isfinite(tensor).all().item() for tensor in (h64, w64, basis)):
        raise ValueError("h, w and U must be finite.")
    rank = basis.shape[1]
    if rank:
        identity = torch.eye(rank, device=h.device, dtype=basis.dtype)
        gram_error = (basis.mT @ basis - identity).abs().max().item()
        if gram_error > _BASIS_ATOL:
            raise ValueError("U must have orthonormal columns (max Gram error <= 1e-5).")
        if gram_error > _GEOMETRY_RTOL:
            # Preserve the span while removing round-off from a lower-precision basis.
            basis, _ = torch.linalg.qr(basis, mode="reduced")

    score = torch.dot(w64, h64).item() - theta
    if not math.isfinite(score):
        raise ValueError("B(h) must be finite in float64.")
    return h64, w64, basis, theta, epsilon_v, rho, score


def _boundary_met(after: float, before: float, shift: float) -> bool:
    return after >= -_GEOMETRY_RTOL * max(abs(before), abs(shift))


def _total_met(norm: float, rho: float) -> bool:
    if rho == 0:
        return norm == 0
    return norm <= rho or norm - rho <= _GEOMETRY_RTOL * max(norm, rho)


def _visual_met(change: float, epsilon_v: float, norm: float) -> bool:
    return change <= epsilon_v or change - epsilon_v <= _GEOMETRY_RTOL * norm


@torch.no_grad()
def solve_visual_protection(
    h: Tensor, w: Tensor, theta, U: Tensor, epsilon_v, rho
) -> tuple[Tensor, CorrectionDiagnostics]:
    """Return the float64 correction and its diagnostics for a single hidden state.

    w and theta are in the same affine score scale. w is used as supplied.
    epsilon_v and rho are absolute L2 lengths in activation units. epsilon_v=inf
    disables the visual constraint. An empty U protects the zero subspace.
    """
    _, direction, basis, _, epsilon_v, rho, before = _geometry(h, w, theta, U, epsilon_v, rho)
    gap = max(0.0, -before)
    zero = torch.zeros_like(direction)
    w_norm = direction.norm().item()
    a, b = None, None

    def unchanged(status: Status, required: float | None = None):
        return zero, CorrectionDiagnostics(
            status, before, before, gap, required, 0.0, 0.0,
            w_norm if math.isfinite(w_norm) else None, a, b,
        )

    if not math.isfinite(w_norm) or w_norm <= _MIN_DIRECTION_NORM:
        return unchanged("invalid_direction")
    if before >= 0:
        return unchanged("safe", 0.0)

    parallel = basis @ (basis.mT @ direction)
    perpendicular = direction - parallel
    # Remove subtraction round-off that can dominate a small orthogonal component.
    perpendicular = perpendicular - basis @ (basis.mT @ perpendicular)
    a, b = parallel.norm().item(), perpendicular.norm().item()
    free_length = gap / w_norm
    degeneracy = _GEOMETRY_RTOL * w_norm
    if not (math.isfinite(a) and math.isfinite(b)):
        return unchanged("numerical_failure")
    if max(a, b) <= degeneracy:
        return unchanged("invalid_direction")
    if epsilon_v == math.inf:
        candidate = free_length * (direction / w_norm)
    elif a <= degeneracy:
        candidate = (gap / b) * (perpendicular / b)
    elif b <= degeneracy:
        length = gap / a
        if not math.isfinite(length):
            return unchanged("numerical_failure")
        if not _visual_met(length, epsilon_v, length):
            return unchanged("visual_unreachable")
        candidate = length * (parallel / a)
    elif free_length * (a / w_norm) <= epsilon_v:
        candidate = free_length * (direction / w_norm)
    else:
        t = epsilon_v
        u = (gap - a * t) / b
        candidate = t * (parallel / a) + u * (perpendicular / b)

    required = candidate.norm().item()
    if not math.isfinite(required):
        return unchanged("numerical_failure")
    if not _total_met(required, rho):
        return unchanged("total_unreachable", required)

    visual = (basis.mT @ candidate).norm().item()
    shift = torch.dot(direction, candidate).item()
    after = before + shift
    if (
        not math.isfinite(after)
        or not math.isfinite(visual)
        or not _boundary_met(after, before, shift)
        or not _visual_met(visual, epsilon_v, required)
    ):
        return unchanged("numerical_failure", required)
    return candidate, CorrectionDiagnostics(
        "applied", before, after, gap, required, required, visual, w_norm, a, b,
    )


@torch.no_grad()
def audit_writeback(
    h: Tensor, written: Tensor, w: Tensor, theta, U: Tensor, epsilon_v, rho
) -> WritebackDiagnostics:
    """Measure the actual displacement and score on a state cast back to h.dtype."""
    base, direction, basis, theta, epsilon_v, rho, before = _geometry(h, w, theta, U, epsilon_v, rho)
    _float_tensor(written, "written")
    if written.shape != h.shape or written.dtype != h.dtype or written.device != h.device:
        raise ValueError("written must have the original shape, dtype and device.")
    actual = written.double()
    displacement = actual - base
    after = torch.dot(direction, actual).item() - theta
    norm = displacement.norm().item()
    visual = (basis.mT @ displacement).norm().item()
    if not all(math.isfinite(value) for value in (after, norm, visual)):
        return WritebackDiagnostics(before, None, None, None, False, False, False, False)
    return WritebackDiagnostics(
        before, after, norm, visual, _boundary_met(after, before, after - before),
        _total_met(norm, rho), _visual_met(visual, epsilon_v, norm), True,
    )
