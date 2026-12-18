import math

import numpy as np
import pytest

from beam_verifier.token_parity import metrics


def test_direction_offsets_and_chunking() -> None:
    reference = np.log([[0.8, 0.1, 0.1], [0.5, 0.25, 0.25]])
    candidate = np.log([[0.2, 0.7, 0.1], [0.5, 0.25, 0.25]])
    expected = [0.8 * math.log(4) + 0.1 * math.log(1 / 7), 0.0]
    for chunk in (1, 8):
        np.testing.assert_allclose(
            metrics.position_kl(reference, candidate + 13, "logits", rows_per_chunk=chunk), expected, atol=1e-14
        )
        np.testing.assert_allclose(
            metrics.position_kl(reference, candidate.astype(np.float32), "logprobs", rows_per_chunk=chunk),
            expected,
            atol=1e-7,
        )


def test_mass_redistribution_with_same_top_and_target() -> None:
    reference = np.log([[0.5, 0.3, 0.2]])
    assert metrics.position_kl(reference, np.log([[0.5, 0.1, 0.4]]), "logprobs")[0] > 0.1
    assert metrics.position_kl(reference, reference, "logits")[0] == 0


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf, 0.0])
def test_invalid_logprob_row(score: float) -> None:
    with pytest.raises(ValueError):
        metrics.position_kl(np.zeros((1, 2)), np.array([[score, 0.0]]), "logprobs")


def test_position_top1_agreement_is_shift_invariant_and_rejects_nonfinite() -> None:
    reference = np.array([[2.0, 1.0, 0.0], [0.1, 0.9, 0.2]], dtype=np.float32)
    candidate = np.array([[12.0, 11.0, 10.0], [5.0, 4.0, 3.0]], dtype=np.float64)
    ref_ids, cand_ids, agreed = metrics.position_top1(reference, candidate)
    assert ref_ids.tolist() == [0, 1]
    assert cand_ids.tolist() == [0, 0]
    assert agreed.tolist() == [True, False]

    with pytest.raises(ValueError, match="finite"):
        metrics.position_top1(reference, np.array([[math.nan, 0.0, 0.0], [0.0, 1.0, 0.0]]))
