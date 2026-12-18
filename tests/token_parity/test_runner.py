import dataclasses
import json
import math
import pathlib

import click.testing
import httpx
import numpy as np
import pytest

from beam_verifier import cli
from beam_verifier.reporting import run_store
from beam_verifier.token_parity import dataset, runner
from beam_verifier.token_parity.adapters import vllm


@pytest.fixture
def cases() -> list[dataset.Case]:
    first = dataset.Case(
        "short", [0, 0, 0, 1], 2, [1, 2], np.array([[50.0, -50.0], [0.0, 0.0]], dtype=np.float32), "code"
    )
    second = dataset.Case("long", [0] * 200 + [1], 200, [199], np.zeros((1, 2), dtype=np.float32), "reasoning")
    return [first, second]


@pytest.fixture
def run(tmp_path: pathlib.Path, oracle: pathlib.Path) -> runner.Run:
    return runner.Run(
        str(oracle),
        None,
        "smoke",
        "candidate",
        "https://example.invalid/scores",
        vllm.VLLMAdapter({}, "logprobs"),
        ("dtype=bf16",),
        tmp_path / "run",
    )


def _response(request: httpx.Request, *, logits: bool = False) -> httpx.Response:
    ids = json.loads(request.content)["prompt"]
    uniform = 0.0 if logits else -math.log(2)
    rows: list[dict[str, dict[str, float]] | None] = [None]
    for position in range(len(ids) - 1):
        scores = (uniform, uniform)
        if position == 1:
            scores = (-50.0, 50.0) if logits else (-100.0, 0.0)
        rows.append({str(i): {"logprob": score} for i, score in enumerate(scores)})
    return httpx.Response(200, json={"choices": [{"prompt_token_ids": ids, "prompt_logprobs": rows}]})


def _token_parity_args(run: runner.Run, score_format: str = "vllm") -> list[str]:
    return [
        "token-parity",
        "--score-format",
        score_format,
        "--score-url",
        run.url,
        "--model-name",
        run.model,
        "--dataset",
        run.source,
    ]


def test_large_valid_kl_is_success_and_percentiles_pool_positions(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(_response).handle_request)
    result = click.testing.CliRunner().invoke(cli.cli, [*_token_parity_args(run), "--output-dir", str(run.directory)])
    assert result.exit_code == 0, result.output
    assert "3/3 positions" in result.output
    report = json.loads((run.directory / "kl.json").read_bytes())
    assert report["status"] == "completed"
    assert report["score_format"] == "vllm"
    assert report["cases"][0]["score_representation"] == "logprobs"
    assert report["kl_nats"] == pytest.approx({"mean": 100 / 3, "p99": 98.0, "max": 100.0})
    assert report["top1_agreement"] == pytest.approx(2 / 3)
    assert report["cases"][0]["top1_agreement"] == pytest.approx(0.5)
    assert report["cases"][1]["top1_agreement"] == pytest.approx(1.0)
    assert report["prefix_length_buckets"]["129-1024"]["positions"] == 1
    assert report["prefix_length_buckets"]["129-1024"]["top1_agreement"] == pytest.approx(1.0)
    assert "Top-1 agreement: 66.67%" in result.output
    rows = [json.loads(line) for line in (run.directory / "positions.jsonl").read_text().splitlines()]
    assert [(r["position"], r["target_token_id"], r["top1_agree"]) for r in rows] == [
        (1, 0, False),
        (2, 1, True),
        (199, 1, True),
    ]


def test_vllm_default_rejects_unnormalized_scores(run: runner.Run, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda request: _response(request, logits=True))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)
    result = click.testing.CliRunner().invoke(cli.cli, [*_token_parity_args(run), "--output-dir", str(run.directory)])
    assert result.exit_code == 1
    assert "logprobs are not normalized" in result.output
    report = json.loads((run.directory / "kl.json").read_bytes())
    assert report["status"] == "incomplete"
    assert report["completed_positions"] == 0


def test_sglang_writes_kl_report_in_default_directory(
    run: runner.Run, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["routed_dp_rank"] == 0
        if "top_logprobs_num" in body:
            return httpx.Response(400, text="top_logprobs must be an integer in [0, 2], got 3.")
        uniform = [[-math.log(2), 0, None], [-math.log(2), 1, None]]
        rows = [None] + [uniform if ids else None for ids in body["token_ids_logprob_rows"]]
        return httpx.Response(
            200, json={"prompt_token_ids": body["input_ids"], "meta_info": {"input_token_ids_logprobs": rows}}
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(serve).handle_request)
    monkeypatch.setattr(run_store, "default_runs_dir", lambda: tmp_path)
    result = click.testing.CliRunner().invoke(
        cli.cli, [*_token_parity_args(run, "sglang"), "--model-kwargs", "extra_body={routed_dp_rank: 0}"]
    )
    assert result.exit_code == 0, result.output
    (directory,) = tmp_path.glob("*-candidate-token-parity")
    assert json.loads((directory / "kl.json").read_bytes())["score_format"] == "sglang"
    assert (directory / "positions.jsonl").is_file()


def test_token_parity_forwards_model_kwargs_and_scores_raw_logits(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["user"] == "test-user"
        assert body["seed"] == 7
        assert body["priority"] == 3
        assert body["prompt_logprobs"] == -1
        assert not {"extra_body", "logprobs_mode", "score_representation"} & body.keys()
        return _response(request, logits=True)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(serve).handle_request)
    args = [
        *_token_parity_args(run),
        "--score-representation",
        "logits",
        "--output-dir",
        str(run.directory),
        "--model-kwargs",
        "user=test-user",
        "seed=7",
        "--model-kwargs",
        "extra_body={priority: 3}",
    ]
    result = click.testing.CliRunner().invoke(cli.cli, args)
    assert result.exit_code == 0, result.output
    report = json.loads((run.directory / "kl.json").read_bytes())
    assert report["cases"][0]["score_representation"] == "logits"
    assert report["kl_nats"]["mean"] == pytest.approx(100 / 3)


@pytest.mark.parametrize(
    ("score_format", "option", "value", "error"),
    [
        ("vllm", "--model-kwargs", "extra_body={prompt_logprobs: 2}", "prompt_logprobs"),
        ("vllm", "--model-kwargs", "extra_body={logprobs_mode: raw_logits}", "logprobs_mode"),
        ("vllm", "--vllm-logprobs-mode", "raw_logprobs", "No such option"),
        ("vllm", "--score-representation", "processed_logprobs", "processed_logprobs"),
        ("vllm", "--score-representation", "processed_logits", "processed_logits"),
        ("sglang", "--score-representation", "logits", "logprobs"),
        ("dense", "--model-kwargs", "extra_body={input_ids: [1]}", "input_ids"),
        ("dense", "--model-kwargs", "scored_positions=[0]", "scored_positions"),
        ("dense", "--model-kwargs", "representation=logits", "representation"),
    ],
)
def test_token_parity_rejects_invalid_scoring_options_before_creating_run(
    run: runner.Run, score_format: str, option: str, value: str, error: str
) -> None:
    args = [*_token_parity_args(run, score_format), "--output-dir", str(run.directory), option, value]
    result = click.testing.CliRunner().invoke(cli.cli, args)
    assert result.exit_code == 2
    assert error in result.output
    assert not run.directory.exists()


def test_dense_reports_kl_for_selected_positions(run: runner.Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        uniform = [-math.log(2)] * 2
        return httpx.Response(
            200,
            json={
                **body,
                "vocabulary_order": "ascending_token_id_from_zero",
                "score_semantics": "post_architecture_pre_sampling",
                "representation": "logprobs",
                "scores": [[-100.0, 0.0] if pos == 1 else uniform for pos in body["scored_positions"]],
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(serve).handle_request)
    args = [*_token_parity_args(run, "dense"), "--output-dir", str(run.directory)]
    result = click.testing.CliRunner().invoke(cli.cli, args)
    assert result.exit_code == 0, result.output
    report = json.loads((run.directory / "kl.json").read_bytes())
    assert report["score_format"] == "dense"
    assert report["kl_nats"] == pytest.approx({"mean": 100 / 3, "p99": 98.0, "max": 100.0})


def test_run_records_partial_coverage(run: runner.Run) -> None:
    def fail_second(request: httpx.Request) -> httpx.Response:
        if len(json.loads(request.content)["prompt"]) > 4:
            return httpx.Response(503)
        return _response(request)

    with httpx.Client(transport=httpx.MockTransport(fail_second)) as client:
        report = runner.measure(run, client, lambda _: None)
    assert report["status"] == "incomplete"
    assert report["failed_case_id"] == "long"
    assert report["completed_cases"] == 1
    assert report["completed_positions"] == 2
    assert report["expected_positions"] == 3
    assert "503" in str(report["error"])


def test_redirect_keeps_query_parameters_out_of_cli_and_report(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = dataclasses.replace(run, url="https://EXAMPLE.invalid:443/scores?token=sample-input")
    redirect = httpx.Response(307, headers={"Location": "https://example.invalid/other?token=sample-output"})
    transport = httpx.MockTransport(lambda request: redirect)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)
    result = click.testing.CliRunner().invoke(cli.cli, [*_token_parity_args(run), "--output-dir", str(run.directory)])
    assert result.exit_code == 1
    report = (run.directory / "kl.json").read_text()
    for output in (result.output, report):
        assert "307" in output
        assert "sample-input" not in output
        assert "sample-output" not in output


def test_corrupt_artifact_produces_failure_report(run: runner.Run) -> None:
    run.directory.mkdir()
    unrelated = run.directory / "kl.tmp"
    unrelated.write_text("keep")
    (pathlib.Path(run.source) / "data/0.parquet").write_bytes(b"damaged")
    with httpx.Client(transport=httpx.MockTransport(_response)) as client:
        report = runner.measure(dataclasses.replace(run, url=run.url + "?private-key=example"), client, lambda _: None)
    assert report["status"] == "incomplete"
    assert report["completed_positions"] == 0
    assert report["expected_cases"] == 2
    assert unrelated.read_text() == "keep"
    assert "private-key" not in (run.directory / "kl.json").read_text()


def test_extra_headers_sent_as_http_headers_and_kept_out_of_report(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "synthetic-subscription-key-54321"
    seen_headers: list[str | None] = []

    def serve(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("ocp-apim-subscription-key"))
        body = json.loads(request.content)
        assert "extra_headers" not in body
        return _response(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(serve).handle_request)
    result = click.testing.CliRunner().invoke(
        cli.cli,
        [
            *_token_parity_args(run),
            "--model-kwargs",
            f"extra_headers={{Ocp-Apim-Subscription-Key: {secret}}}",
            "--output-dir",
            str(run.directory),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen_headers == [secret, secret]
    assert secret not in (run.directory / "kl.json").read_text()
    assert secret not in (run.directory / "positions.jsonl").read_text()


def test_lowercase_authorization_header_replaces_default_without_duplication(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = "Bearer custom-lowercase-token"
    seen_auth_lists: list[list[str]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        seen_auth_lists.append(request.headers.get_list("authorization"))
        return _response(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(serve).handle_request)
    result = click.testing.CliRunner().invoke(
        cli.cli,
        [
            *_token_parity_args(run),
            "--model-kwargs",
            f"extra_headers={{authorization: '{custom}'}}",
            "--output-dir",
            str(run.directory),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen_auth_lists == [[custom], [custom]]


def test_malformed_extra_headers_and_transport_errors_do_not_leak_secrets(
    run: runner.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "synthetic-secret-value-99999"
    bad_result = click.testing.CliRunner().invoke(
        cli.cli,
        [
            *_token_parity_args(run),
            "--model-kwargs",
            f"extra_headers=[{secret}]",
            "--output-dir",
            str(run.directory),
        ],
    )
    assert bad_result.exit_code != 0
    assert secret not in bad_result.output

    def fail_protocol(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.LocalProtocolError(f"Illegal header value b'Bearer {secret}\\n'")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(fail_protocol).handle_request)
    proto_result = click.testing.CliRunner().invoke(
        cli.cli,
        [*_token_parity_args(run), "--output-dir", str(run.directory)],
    )
    assert proto_result.exit_code == 1
    assert secret not in proto_result.output
    report = (run.directory / "kl.json").read_text()
    assert secret not in report
    assert "LocalProtocolError" in report
