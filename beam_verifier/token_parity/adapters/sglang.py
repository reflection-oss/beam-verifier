"""SGLang /generate requests with token-ID alternatives at selected prompt rows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from beam_verifier import options
from beam_verifier.token_parity import scoring

if TYPE_CHECKING:
    import httpx


def _entries(row: object) -> Iterable[tuple[object, object]]:
    if not isinstance(row, list):
        raise scoring.UnsupportedScoring("Missing a requested SGLang vocabulary row.")
    for entry in row:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("Invalid SGLang [logprob, token ID, text] entry.")
        yield entry[1], entry[0]


class SGLangAdapter:
    format_name: ClassVar[str] = "sglang"

    def __init__(self, model_kwargs: dict[str, object], representation: scoring.Representation) -> None:
        """Configure full-vocabulary logprobs at selected prompt rows."""
        if representation != "logprobs":
            raise scoring.UnsupportedScoring("The sglang format only supports logprobs.")
        fields = scoring.request_fields(
            model_kwargs,
            {
                "input_ids",
                "text",
                "input_embeds",
                "return_logprob",
                "return_prompt_token_ids",
                "logprob_start_len",
                "token_ids_logprob",
                "token_ids_logprob_rows",
                "top_logprobs_num",
                "max_tokens",
                "max_new_tokens",
            },
        )
        params = fields.get("sampling_params", {})
        if not isinstance(params, dict):
            raise ValueError("sampling_params must be a mapping.")
        if conflicts := params.keys() & {"max_new_tokens", "temperature", "n"}:
            raise ValueError(f"token-parity controls these sampling_params fields: {', '.join(sorted(conflicts))}.")
        self._fields = options.merge_options(
            fields,
            {
                "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
                "return_logprob": True,
                "logprob_start_len": 0,
            },
        )

    def score(self, client: httpx.Client, url: str, request: scoring.Request) -> scoring.ScoreRows:
        """Read selected prompt rows across the declared vocabulary."""
        import numpy as np  # noqa: PLC0415

        ids, positions, size = request.input_ids, request.scored_positions, request.vocabulary_size
        vocab = list(range(size))
        selected = set(positions)
        response = scoring.post(
            client,
            url,
            {
                **self._fields,
                "input_ids": list(ids),
                "return_prompt_token_ids": True,
                "token_ids_logprob_rows": [vocab if i in selected else [] for i in range(len(ids) - 1)],
            },
        )
        scoring.check_echo(response.get("prompt_token_ids"), ids)
        meta = response.get("meta_info")
        if not isinstance(meta, dict):
            raise scoring.UnsupportedScoring("Missing SGLang scoring metadata.")
        rows = meta.get("input_token_ids_logprobs")
        if not isinstance(rows, list) or len(rows) != len(ids) or rows[0] is not None:
            raise scoring.UnsupportedScoring("Missing or misaligned SGLang prompt vocabulary rows.")
        if any(rows[i + 1] not in (None, []) for i in range(len(ids) - 1) if i not in selected):
            raise ValueError("SGLang returned vocabulary rows at unexpected prompt positions.")
        observed = {key: meta[key] for key in ("weight_version", "prompt_tokens", "completion_tokens") if key in meta}
        observed["vocabulary_size"] = size
        return scoring.ScoreRows(
            np.stack([scoring.vocabulary_row(_entries(rows[i + 1]), size) for i in positions]),
            "logprobs",
            "full_sequence",
            observed,
        )
