"""Full-vocabulary teacher-forced KL in nats."""

import numpy as np
import numpy.typing as npt

from beam_verifier.token_parity import scoring

LOG_MASS_TOLERANCE = 1e-5


def _normalized(
    scores: npt.NDArray[np.float64], *, check_log_mass: bool, label: str = "candidate"
) -> npt.NDArray[np.float64]:
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite on the complete vocabulary")
    maximum = scores.max(axis=1, keepdims=True)
    shifted = scores - maximum
    log_sum = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    if check_log_mass and np.any(np.abs(maximum + log_sum) > LOG_MASS_TOLERANCE):
        raise ValueError(f"{label} logprobs are not normalized on the full vocabulary")
    return shifted - log_sum


def validate_logprobs(
    scores: npt.NDArray[np.floating],
    *,
    label: str = "reference",
    rows_per_chunk: int = 8,
) -> None:
    """Verify that every full-vocabulary logprob row sums to 1 within LOG_MASS_TOLERANCE."""
    if rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be positive")
    if scores.ndim != 2 or not scores.size:
        raise ValueError("expected nonempty [positions, vocabulary] scores")
    if scores.dtype.kind != "f":
        raise ValueError("expected floating-point scores")
    for start in range(0, len(scores), rows_per_chunk):
        _normalized(
            scores[start : start + rows_per_chunk].astype(np.float64, copy=False), check_log_mass=True, label=label
        )


def position_kl(
    reference_logits: npt.NDArray[np.floating],
    candidate_scores: npt.NDArray[np.floating],
    representation: scoring.Representation,
    *,
    rows_per_chunk: int = 8,
) -> npt.NDArray[np.float64]:
    """Compute KL(reference || deployment) across each full vocabulary row."""
    if representation not in ("logits", "logprobs"):
        raise ValueError(f"unknown score representation {representation!r}")
    if rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be positive")
    if reference_logits.ndim != 2 or reference_logits.shape != candidate_scores.shape or not reference_logits.size:
        raise ValueError("expected matching nonempty [positions, vocabulary] scores")
    if reference_logits.dtype.kind != "f" or candidate_scores.dtype.kind != "f":
        raise ValueError("expected floating-point scores")

    result = np.empty(len(reference_logits), dtype=np.float64)
    for start in range(0, len(result), rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        reference = _normalized(reference_logits[rows].astype(np.float64, copy=False), check_log_mass=False)
        candidate = _normalized(
            candidate_scores[rows].astype(np.float64, copy=False), check_log_mass=representation == "logprobs"
        )
        values = (np.exp(reference) * (reference - candidate)).sum(axis=1)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite FP64 KL reduction")
        result[rows] = np.maximum(values, 0)
    return result


def position_top1(
    reference_logits: npt.NDArray[np.floating],
    candidate_scores: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Return reference top-1 IDs, candidate top-1 IDs, and per-position agreement."""
    if reference_logits.ndim != 2 or reference_logits.shape != candidate_scores.shape or not reference_logits.size:
        raise ValueError("expected matching nonempty [positions, vocabulary] scores")
    if reference_logits.dtype.kind != "f" or candidate_scores.dtype.kind != "f":
        raise ValueError("expected floating-point scores")
    if not np.isfinite(reference_logits).all() or not np.isfinite(candidate_scores).all():
        raise ValueError("scores must be finite on the complete vocabulary")
    reference_top1 = np.argmax(reference_logits, axis=1).astype(np.int64)
    candidate_top1 = np.argmax(candidate_scores, axis=1).astype(np.int64)
    return reference_top1, candidate_top1, (reference_top1 == candidate_top1)
