"""Transport contracts for selected teacher-forced scores."""

import json

import httpx
import numpy as np
import pytest

from beam_verifier.token_parity import scoring
from beam_verifier.token_parity.adapters import dense, registry, sglang, vllm

_URL = "https://scoring.test/operator/exact-route"
_IDS = [1, 0, 2, 1, 0]
_ROW = [[-1.5, 2, None], [-0.8, 1, None], [-1.1, 0, None]]


@pytest.mark.parametrize("name", registry.ADAPTERS)
def test_registered_adapter_reports_its_format(name: str) -> None:
    adapter = registry.ADAPTERS[name]({}, "logprobs")
    assert adapter.format_name == name


def test_sglang_exact_ids_and_selected_positions() -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == _URL
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["priority"] == 3
        assert body["sampling_params"] == {"max_new_tokens": 0, "temperature": 1.0, "skip_special_tokens": False}
        assert body == {
            "input_ids": _IDS,
            "priority": 3,
            "sampling_params": {"max_new_tokens": 0, "temperature": 1.0, "skip_special_tokens": False},
            "return_logprob": True,
            "return_prompt_token_ids": True,
            "logprob_start_len": 0,
            "token_ids_logprob_rows": [[], [0, 1, 2], [], [0, 1, 2]],
        }
        other_row = [[-3, 0, None], [-2, 1, None], [-1, 2, None]]
        return httpx.Response(
            200,
            json={
                "prompt_token_ids": _IDS,
                "meta_info": {"input_token_ids_logprobs": [None, None, _ROW, None, other_row], "weight_version": "v2"},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(serve), headers={"authorization": "Bearer test-key"}) as client:
        adapter = sglang.SGLangAdapter(
            {"extra_body": {"priority": 3, "sampling_params": {"skip_special_tokens": False}}}, "logprobs"
        )
        result = adapter.score(client, _URL, scoring.Request("beam", _IDS, [3, 1], 3))
    np.testing.assert_array_equal(result.scores, [[-3, -2, -1], [-1.1, -0.8, -1.5]])
    assert result.metadata == {"weight_version": "v2", "vocabulary_size": 3}
    assert (result.representation, result.execution_mode) == ("logprobs", "full_sequence")


@pytest.mark.parametrize(
    ("echo", "row", "expected"),
    [
        ([0, *_IDS], _ROW, "exact requested prompt"),
        (_IDS, _ROW[:-1], "Incomplete vocabulary"),
        (_IDS, [_ROW[1], _ROW[1], _ROW[0]], "Duplicate vocabulary ID"),
        (_IDS, [[0.1, "0", None]], "Invalid vocabulary ID"),
        (_IDS, [[False, 0, None]], "Invalid score"),
        (_IDS, None, "Missing a requested"),
    ],
)
def test_sglang_malformed_scores(echo: list[int], row: object, expected: str) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"prompt_token_ids": echo, "meta_info": {"input_token_ids_logprobs": [None, None, row, None, None]}},
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as client, pytest.raises(ValueError, match=expected):
        sglang.SGLangAdapter({}, "logprobs").score(client, _URL, scoring.Request("beam", _IDS, [1], 3))


def test_vllm_scores_use_integer_ids_and_ignore_generated_token() -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "model": "my-model",
            "prompt": [1, 0, 1],
            "prompt_logprobs": -1,
            "max_tokens": 1,
            "add_special_tokens": False,
            "return_token_ids": True,
            "temperature": 1.0,
        }
        one = {"1": {"logprob": -2.0}, "0": {"logprob": -1.0}}
        two = {"0": {"logprob": -3.0}, "1": {"logprob": -4.0}}
        choice = {"prompt_token_ids": [1, 0, 1], "prompt_logprobs": [None, one, two], "token_ids": [0]}
        return httpx.Response(200, json={"model": "deployed-name", "choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        result = vllm.VLLMAdapter({}, "logprobs").score(client, _URL, scoring.Request("my-model", [1, 0, 1], [1, 0], 2))
    np.testing.assert_array_equal(result.scores, [[-3, -4], [-1, -2]])
    assert result.metadata == {"model": "deployed-name", "model_matches_request": False}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ('{"0":{"logprob":-1},"0":{"logprob":-2}}', "Duplicate JSON"),
        ('{"0":{"logprob":-1}}', "Incomplete vocabulary"),
        ('{"0":{"logprob":-1},"01":{"logprob":-2}}', "Invalid vLLM token ID"),
        ('{"0":{"logprob":-1},"2":{"logprob":-2}}', "Invalid vocabulary ID"),
        ('{"0":{"logprob":-1},"1":{"logprob":NaN}}', "Non-finite JSON"),
        ('{"0":{"logprob":-1},"1":{"logprob":-9999}}', "non-finite score sentinel"),
    ],
)
def test_vllm_corrupt_or_truncated_response(row: str, expected: str) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='{"choices":[{"prompt_token_ids":[1,0],"prompt_logprobs":[null,' + row + "]}]}")

    with httpx.Client(transport=httpx.MockTransport(serve)) as client, pytest.raises(ValueError, match=expected):
        vllm.VLLMAdapter({}, "logprobs").score(client, _URL, scoring.Request("m", [1, 0], [0], 2))


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"extra_body": {"input_ids": [0]}}, "input_ids"),
        ({"extra_body": {"token_ids_logprob_rows": []}}, "token_ids_logprob_rows"),
        ({"extra_body": {"sampling_params": {"max_new_tokens": 1}}}, "max_new_tokens"),
        ({"extra_body": {"sampling_params": 3}}, "sampling_params"),
        ({"stream": True}, "stream"),
        ({"seed": 2, "extra_body": {"seed": 3}}, "seed"),
    ],
)
def test_sglang_rejects_ambiguous_or_reserved_fields(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        sglang.SGLangAdapter(kwargs, "logprobs")


@pytest.mark.parametrize(
    "field",
    [
        "prompt",
        "return_token_ids",
        "add_special_tokens",
        "logprobs_mode",
        "score_representation",
        "truncate_prompt_tokens",
    ],
)
def test_vllm_rejects_prompt_and_server_overrides(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        vllm.VLLMAdapter({"extra_body": {field: 1}}, "logprobs")


def _dense_response() -> dict[str, object]:
    return {
        "model": "known",
        "input_ids": [0, 1, 0],
        "scored_positions": [1, 0],
        "vocabulary_order": "ascending_token_id_from_zero",
        "score_semantics": "post_architecture_pre_sampling",
        "representation": "logits",
        "scores": [[1.2, -8.0], [0, 1.0]],
        "metadata": {"engine": "test"},
    }


def test_dense_explicit_logits_contract() -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "model": "known",
            "input_ids": [0, 1, 0],
            "scored_positions": [1, 0],
            "priority": 3,
        }
        return httpx.Response(200, json=_dense_response())

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        adapter = dense.DenseAdapter({"extra_body": {"priority": 3}}, "logits")
        result = adapter.score(client, _URL, scoring.Request("known", [0, 1, 0], [1, 0], 2))
    np.testing.assert_array_equal(result.scores, [[1.2, -8.0], [0, 1.0]])
    assert (result.representation, result.execution_mode) == ("logits", "full_sequence")
    assert result.metadata == {"model": "known", "engine": "test"}


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("model", "different"),
        ("representation", "logprobs"),
        ("representation", "probabilities"),
        ("score_semantics", "post_sampling"),
        ("vocabulary_order", "sorted_by_score"),
        ("input_ids", [1, 0, 1]),
        ("input_ids", [False, 1, 0]),
        ("scored_positions", [0, 1]),
        ("scored_positions", [1.0, 0]),
        ("scores", [[1.0, 0.2]]),
        ("scores", [[1.0, 0.2], [1.0]]),
        ("scores", [[1.0, 0.2], [1.0, 2.0, 3.0]]),
        ("scores", [[1.0, "0.2"], [0, 1]]),
        ("scores", [[True, 0.2], [0, 1]]),
        ("scores", [[float("inf"), 0.2], [0, 1]]),
    ],
)
def test_dense_rejects_malformed_contract(key: str, bad: object) -> None:
    raw = json.dumps({**_dense_response(), key: bad})
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=raw))) as client:
        with pytest.raises(ValueError):
            dense.DenseAdapter({}, "logits").score(client, _URL, scoring.Request("known", [0, 1, 0], [1, 0], 2))
