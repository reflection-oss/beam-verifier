"""vLLM-compatible completions with full prompt scores keyed by token ID."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from beam_verifier.token_parity import scoring

if TYPE_CHECKING:
    import httpx


def _entries(row: object) -> Iterable[tuple[int, object]]:
    if not isinstance(row, dict):
        raise scoring.UnsupportedScoring("Missing a requested vLLM vocabulary row.")
    for key, entry in row.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or str(int(key)) != key:
            raise ValueError(f"Invalid vLLM token ID key {key!r}.")
        if not isinstance(entry, dict) or "logprob" not in entry:
            raise ValueError(f"Missing vLLM score for vocabulary ID {key}.")
        value = entry["logprob"]
        # vLLM's OpenAI serializer maps negative infinity to this sentinel.
        if value == -9999.0:
            raise ValueError(f"vLLM returned its non-finite score sentinel for vocabulary ID {key}.")
        yield int(key), value


class VLLMAdapter:
    format_name: ClassVar[str] = "vllm"

    def __init__(self, model_kwargs: dict[str, object], representation: scoring.Representation) -> None:
        """Protect prompt identity, full vocabulary coverage and score alignment."""
        self._representation = representation
        self._fields = scoring.request_fields(
            model_kwargs,
            {
                "prompt",
                "prompt_embeds",
                "prompt_logprobs",
                "max_tokens",
                "max_completion_tokens",
                "add_special_tokens",
                "return_token_ids",
                "truncate_prompt_tokens",
                "echo",
                "logprobs",
            },
        )

    def score(self, client: httpx.Client, url: str, request: scoring.Request) -> scoring.ScoreRows:
        """Interpret the logprob field using the configured score representation."""
        import numpy as np  # noqa: PLC0415

        ids, positions, size = request.input_ids, request.scored_positions, request.vocabulary_size
        model = request.model
        response = scoring.post(
            client,
            url,
            {
                **self._fields,
                "model": model,
                "prompt": list(ids),
                "prompt_logprobs": -1,
                "max_tokens": 1,
                "add_special_tokens": False,
                "return_token_ids": True,
                "temperature": 1.0,
            },
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Expected one vLLM completion choice.")
        choice = choices[0]
        scoring.check_echo(choice.get("prompt_token_ids"), ids)
        rows = choice.get("prompt_logprobs")
        if not isinstance(rows, list) or len(rows) != len(ids) or rows[0] is not None:
            raise scoring.UnsupportedScoring("Missing or misaligned vLLM prompt vocabulary rows.")
        selected = {position: index for index, position in enumerate(positions)}
        scores = np.empty((len(positions), size), dtype=np.float64)
        for position, row in enumerate(rows[1:]):
            dense_row = scoring.vocabulary_row(_entries(row), size)
            if position in selected:
                scores[selected[position]] = dense_row
        return scoring.ScoreRows(
            scores,
            self._representation,
            "full_sequence",
            {"model": response.get("model"), "model_matches_request": response.get("model") == model},
        )
