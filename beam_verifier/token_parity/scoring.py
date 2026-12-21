"""Exact token-ID prompt scoring over deployment APIs."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol

if TYPE_CHECKING:
    import httpx
    import numpy as np
    import numpy.typing as npt

type Representation = Literal["logprobs", "logits"]


@dataclasses.dataclass
class Request:
    """Exact teacher-forcing inputs for one reference case."""

    model: str
    input_ids: Sequence[int]
    scored_positions: Sequence[int]
    vocabulary_size: int

    def __post_init__(self) -> None:
        if (
            type(self.vocabulary_size) is not int
            or self.vocabulary_size < 1
            or any(type(t) is not int or not 0 <= t < self.vocabulary_size for t in self.input_ids)
        ):
            raise ValueError("Invalid vocabulary size or prompt token ID.")
        if (
            len(self.scored_positions) == 0
            or len(set(self.scored_positions)) != len(self.scored_positions)
            or any(type(i) is not int or not 0 <= i < len(self.input_ids) - 1 for i in self.scored_positions)
        ):
            raise ValueError("Requested positions must be distinct logit rows with a following token.")


class UnsupportedScoring(ValueError):
    """The deployment cannot supply a complete pre-sampling distribution."""


@dataclasses.dataclass
class ScoreRows:
    """Dense vocabulary rows in the requested position order."""

    scores: npt.NDArray[np.float64]
    representation: Representation
    execution_mode: Literal["full_sequence", "prefix_replay"]
    metadata: dict[str, object]


class ScoringAdapter(Protocol):
    """A configured endpoint format shared by all cases in a run."""

    format_name: ClassVar[str]

    def score(self, client: httpx.Client, url: str, request: Request) -> ScoreRows:
        """Return complete vocabulary rows in the requested position order."""
        ...


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field or vocabulary ID in scoring response.")
    return fields


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number in scoring response.")
    return value


def post(client: httpx.Client, url: str, body: dict[str, object]) -> dict[str, object]:
    response = client.post(url, json=body)
    if response.status_code in (400, 404, 405, 422, 501):
        raise UnsupportedScoring(
            f"Endpoint rejected the full-vocabulary scoring request (HTTP {response.status_code})."
        )
    response.raise_for_status()
    data = json.loads(
        response.content, object_pairs_hook=_unique_fields, parse_constant=_finite_float, parse_float=_finite_float
    )
    if not isinstance(data, dict):
        raise ValueError("Expected an object in the scoring response.")
    return data


def check_echo(echo: object, ids: Sequence[int]) -> None:
    if not isinstance(echo, list) or any(type(token) is not int for token in echo) or echo != list(ids):
        raise UnsupportedScoring("Endpoint did not return the exact requested prompt token IDs.")


def vocabulary_row(entries: Iterable[tuple[object, object]], size: int) -> npt.NDArray[np.float64]:
    import numpy as np  # noqa: PLC0415

    scores = np.full(size, np.nan, dtype=np.float64)
    count = 0
    for token_id, value in entries:
        if type(token_id) is not int or not 0 <= token_id < size:
            raise ValueError(f"Invalid vocabulary ID {token_id!r} for size {size}.")
        if not math.isnan(scores[token_id]):
            raise ValueError(f"Duplicate vocabulary ID {token_id}.")
        if (
            not isinstance(value, (float, int))
            or isinstance(value, bool)
            or not -sys.float_info.max <= value <= sys.float_info.max
        ):
            raise ValueError(f"Invalid score for vocabulary ID {token_id}.")
        scores[token_id] = value
        count += 1
    if count != size:
        raise UnsupportedScoring(f"Incomplete vocabulary coverage: received {count} of {size} token IDs.")
    return scores


def request_fields(model_kwargs: dict[str, object], reserved: set[str]) -> dict[str, object]:
    """Flatten OpenAI extra_body for a JSON POST and protect scoring inputs."""
    fields = model_kwargs.copy()
    extra = fields.pop("extra_body", {})
    if not isinstance(extra, dict) or not all(isinstance(key, str) for key in extra):
        raise ValueError("extra_body must be a mapping with string keys.")
    if duplicates := fields.keys() & extra.keys():
        raise ValueError(f"Duplicate request fields in extra_body: {', '.join(sorted(duplicates))}.")
    fields.update(extra)
    if "logprobs_mode" in fields:
        raise ValueError("logprobs_mode is a server setting. Use --score-representation to interpret the response.")
    if "score_representation" in fields:
        raise ValueError("Set score_representation with --score-representation.")
    if "extra_headers" in fields:
        raise ValueError("extra_headers are sent as HTTP headers, not JSON request body fields.")
    if conflicts := fields.keys() & (reserved | {"model", "stream", "n", "temperature"}):
        raise ValueError(f"token-parity controls these scoring fields: {', '.join(sorted(conflicts))}.")
    return fields
