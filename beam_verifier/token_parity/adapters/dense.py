"""Selected full-vocabulary rows in ascending token ID order."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

import pydantic

from beam_verifier.token_parity import scoring

if TYPE_CHECKING:
    import httpx


class _DenseResponse(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(strict=True, allow_inf_nan=False, hide_input_in_errors=True)
    model: str
    input_ids: list[int]
    scored_positions: list[int]
    vocabulary_order: Literal["ascending_token_id_from_zero"]
    score_semantics: Literal["post_architecture_pre_sampling"]
    representation: scoring.Representation
    scores: list[list[float]]
    metadata: dict[str, pydantic.JsonValue] = pydantic.Field(default_factory=dict)


class DenseAdapter:
    format_name: ClassVar[str] = "dense"

    def __init__(self, model_kwargs: dict[str, object], representation: scoring.Representation) -> None:
        self._representation = representation
        self._fields = scoring.request_fields(
            model_kwargs,
            {
                "input_ids",
                "scored_positions",
                "representation",
                "score_semantics",
                "vocabulary_order",
                "vocabulary_size",
            },
        )

    def score(self, client: httpx.Client, url: str, request: scoring.Request) -> scoring.ScoreRows:
        """Require an exact echo and a full row for every requested position."""
        import numpy as np  # noqa: PLC0415

        ids, positions = list(request.input_ids), list(request.scored_positions)
        raw = scoring.post(
            client,
            url,
            {**self._fields, "model": request.model, "input_ids": ids, "scored_positions": positions},
        )
        response = _DenseResponse.model_validate(raw)
        if response.model != request.model or response.input_ids != ids or response.scored_positions != positions:
            raise ValueError("Dense endpoint returned a different model, input sequence or scored positions.")
        if response.representation != self._representation:
            raise ValueError(
                f"Dense endpoint returned {response.representation}, expected --score-representation {self._representation}."
            )
        if len(response.scores) != len(positions) or any(
            len(row) != request.vocabulary_size for row in response.scores
        ):
            raise scoring.UnsupportedScoring("Dense endpoint returned incomplete positions or vocabulary.")
        return scoring.ScoreRows(
            scores=np.asarray(response.scores, dtype=np.float64),
            representation=response.representation,
            execution_mode="full_sequence",
            metadata={**response.metadata, "model": response.model},
        )
