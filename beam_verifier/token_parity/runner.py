"""Run and record an endpoint-only comparison on frozen token sequences."""

import dataclasses
import datetime
import importlib.metadata
import json
import math
import pathlib
import tempfile
import urllib.parse
from collections.abc import Callable

import httpx
import numpy as np

from beam_verifier.token_parity import dataset, metrics, scoring


def _summary(values: list[float]) -> dict[str, float]:
    maximum = max(values)
    mean = math.fsum(value / maximum for value in values) / len(values) * maximum if maximum else 0.0
    return {
        "mean": mean,
        "p99": float(np.percentile(values, 99, method="linear")),
        "max": maximum,
    }


def _bucket(prefix_length: int) -> str:
    if prefix_length <= 128:
        return "1-128"
    if prefix_length <= 1024:
        return "129-1024"
    return "1025+"


@dataclasses.dataclass
class Run:
    source: str
    revision: str | None
    subset: str
    model: str
    url: str
    adapter: scoring.ScoringAdapter
    configuration: tuple[str, ...]
    directory: pathlib.Path


def measure(run: Run, client: httpx.Client, progress: Callable[[str], None]) -> dict[str, object]:
    """Save a summary for every attempted run, including any partial execution."""
    run.directory.mkdir(parents=True, exist_ok=True)
    path = run.directory / "kl.json"
    parsed = urllib.parse.urlsplit(run.url)
    safe_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    cases: list[dict[str, object]] = []
    report: dict[str, object] = {
        "schema_version": 1,
        "verifier_version": importlib.metadata.version("beam-verifier"),
        "started_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "status": "incomplete",
        "direction": "reference || deployment",
        "units": "nats",
        "percentile_method": "linear",
        "dataset": run.source,
        "requested_revision": run.revision,
        "subset": run.subset,
        "candidate_model": run.model,
        "endpoint": safe_url,
        "score_format": run.adapter.format_name,
        "operator_configuration": list(run.configuration),
        "unknown_unless_supplied": [
            "weight identity",
            "engine revision",
            "kernel configuration",
            "scoring path changes",
        ],
        "expected_cases": None,
        "expected_positions": None,
        "completed_cases": 0,
        "completed_positions": 0,
        "cases": cases,
    }
    # Reserve this directory even if two callers start in the same second.
    with path.open("x") as manifest:
        json.dump(report, manifest, allow_nan=False)
    values: list[float] = []
    agreements: list[bool] = []
    buckets: dict[str, list[float]] = {}
    bucket_agreements: dict[str, list[bool]] = {}
    try:
        reference = dataset.open_dataset(run.source, revision=run.revision, subset=run.subset)
        report.update(
            reference=reference.metadata.model_dump(mode="json", exclude_none=True),
            resolved_revision=reference.revision,
            artifact_size_bytes=reference.size_bytes,
            expected_cases=reference.expected_cases,
            expected_positions=reference.expected_positions,
        )
        progress(
            f"{reference.expected_cases} cases, {reference.expected_positions} selected positions, {reference.size_bytes:,} Parquet bytes"
        )
        with (run.directory / "positions.jsonl").open("x") as output:
            for case in reference.cases():
                report["active_case"] = case.case_id
                request = scoring.Request(
                    run.model,
                    case.input_ids,
                    case.scored_positions,
                    reference.metadata.vocabulary_size,
                )
                response = run.adapter.score(client, run.url, request)
                divergences = metrics.position_kl(
                    case.reference_logits, response.scores, response.representation
                ).tolist()
                ref_top1, cand_top1, top1_hits = metrics.position_top1(case.reference_logits, response.scores)
                case_hits = [bool(hit) for hit in top1_hits.tolist()]
                for position, divergence, ref_id, cand_id, hit in zip(
                    case.scored_positions,
                    divergences,
                    ref_top1.tolist(),
                    cand_top1.tolist(),
                    case_hits,
                    strict=True,
                ):
                    output.write(
                        json.dumps(
                            {
                                "case_id": case.case_id,
                                "position": position,
                                "target_token_id": case.input_ids[position + 1],
                                "prefix_length": position + 1,
                                "kl_nats": divergence,
                                "reference_top1_id": int(ref_id),
                                "candidate_top1_id": int(cand_id),
                                "top1_agree": hit,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    bucket_key = _bucket(position + 1)
                    buckets.setdefault(bucket_key, []).append(divergence)
                    bucket_agreements.setdefault(bucket_key, []).append(hit)
                output.flush()
                values.extend(divergences)
                agreements.extend(case_hits)
                cases.append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "input_length": len(case.input_ids),
                        "prompt_length": case.prompt_length,
                        "positions": len(divergences),
                        "kl_nats": _summary(divergences),
                        "top1_agreement": sum(case_hits) / len(case_hits),
                        "score_representation": response.representation,
                        "execution_mode": response.execution_mode,
                        "api_observed": response.metadata,
                    }
                )
                del report["active_case"]
        if len(cases) != reference.expected_cases or len(values) != reference.expected_positions:
            raise ValueError("completed case or position counts differ from the oracle manifest")
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        # The CLI is an isolation boundary. Keep complete cases from a failed run
        # attributable and avoid serializing request headers or response bodies.
        if "active_case" in report:
            report["failed_case_id"] = report.pop("active_case")
        if isinstance(error, httpx.HTTPStatusError):
            # HTTPX includes the normalized request URL and any redirect location.
            report["error"] = f"HTTP {error.response.status_code}"
        elif isinstance(error, httpx.HTTPError):
            # Protocol/transport error messages (e.g. malformed header values) can embed credentials.
            report["error"] = type(error).__name__
        else:
            report["error"] = f"{type(error).__name__}: {str(error).replace(run.url, safe_url)}"
    finally:
        report.update(
            completed_cases=len(cases),
            completed_positions=len(values),
            finished_at=datetime.datetime.now(datetime.UTC).isoformat(),
            kl_nats=_summary(values) if values else None,
            top1_agreement=(sum(agreements) / len(agreements)) if agreements else None,
            prefix_length_buckets={
                key: {
                    "positions": len(rows),
                    **_summary(rows),
                    "top1_agreement": sum(bucket_agreements[key]) / len(bucket_agreements[key]),
                }
                for key, rows in buckets.items()
            },
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=run.directory, delete_on_close=False) as temporary:
            json.dump(report, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            pathlib.Path(temporary.name).replace(path)
    return report
