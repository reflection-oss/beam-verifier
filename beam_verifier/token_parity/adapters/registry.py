"""Scoring formats available to the public token-parity command."""

from collections.abc import Callable

from beam_verifier.token_parity import scoring
from beam_verifier.token_parity.adapters import dense, sglang, vllm

ADAPTERS: dict[str, Callable[[dict[str, object], scoring.Representation], scoring.ScoringAdapter]] = {
    adapter.format_name: adapter for adapter in (sglang.SGLangAdapter, vllm.VLLMAdapter, dense.DenseAdapter)
}
