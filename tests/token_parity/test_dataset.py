import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import pyarrow as pa
import pytest
from pyarrow import parquet

from beam_verifier.token_parity import dataset


@pytest.fixture
def example() -> dataset.Case:
    # Includes signed zero, subnormal and adjacent float32 patterns.
    logits = np.array([[0x80000000, 1, 0x3F800000], [0x3F800001, 7, 2]], dtype=np.uint32).view(np.float32)
    return dataset.Case("first", [2, 1, 0, 1, 2], 2, [1, 3], logits)


@pytest.fixture
def cases(example: dataset.Case) -> list[dataset.Case]:
    return [example, dataclasses.replace(example, case_id="second", category="code")]


def test_read_preserves_bits_context_and_coverage(oracle: pathlib.Path, example: dataset.Case) -> None:
    reference = dataset.open_dataset(str(oracle))
    assert (reference.expected_cases, reference.expected_positions) == (2, 4)
    assert len(reference.shards) == 2
    assert reference.size_bytes == sum(p.stat().st_size for p in oracle.rglob("*.parquet"))
    assert reference.revision == "sha256:" + hashlib.sha256((oracle / dataset.MANIFEST).read_bytes()).hexdigest()
    first, last = reference.cases()
    np.testing.assert_array_equal(first.reference_logits.view(np.uint32), example.reference_logits.view(np.uint32))
    assert first.input_ids == example.input_ids
    assert first.scored_positions == [first.prompt_length - 1, len(first.input_ids) - 2]
    assert (first.category, last.category) == (None, "code")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"reference_logits": np.zeros((2, 3), dtype=np.float64)}, "float32"),
        ({"reference_logits": np.zeros((2, 2), dtype=np.float32)}, "shape"),
        ({"reference_logits": np.full((2, 3), np.nan, dtype=np.float32)}, "nonfinite"),
        ({"input_ids": [0, True, 1]}, "integer IDs"),
        ({"input_ids": [0, 3, 1]}, "integer IDs"),
        ({"scored_positions": [1, 1]}, "distinct"),
        ({"scored_positions": [1, 4]}, "causal"),
        ({"prompt_length": 6}, "boundary"),
    ],
)
def test_invalid_case(example: dataset.Case, change: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        dataclasses.replace(example, **change).validate(vocabulary_size=3)


def test_duplicate_case_ids(oracle: pathlib.Path) -> None:
    reference = dataset.open_dataset(str(oracle))
    duplicate = dataclasses.replace(reference, shards=reference.shards * 2)
    with pytest.raises(ValueError, match="duplicate case_id"):
        list(duplicate.cases())


def test_dotted_shard_filename(oracle: pathlib.Path) -> None:
    path = oracle / dataset.MANIFEST
    manifest = json.loads(path.read_bytes())
    shard = manifest["subsets"]["smoke"][0]
    (oracle / shard["path"]).rename(oracle / "data/part.000.parquet")
    shard["path"] = "data/part.000.parquet"
    path.write_text(json.dumps(manifest))
    assert next(dataset.open_dataset(str(oracle)).cases()).case_id == "first"


@pytest.mark.parametrize(
    "path", ["data/../file.parquet", "data/./file.parquet", "data/.parquet", "/data/part.0.parquet"]
)
def test_invalid_shard_path(path: str) -> None:
    with pytest.raises(ValueError, match="path"):
        dataset.Shard(path=path, sha256="0" * 64, size_bytes=1, cases=1, positions=1)


def test_shard_checksum_checked_before_yield(oracle: pathlib.Path) -> None:
    path = oracle / "data/0.parquet"
    with path.open("r+b") as stream:
        stream.write(b"bad!")
    with pytest.raises(ValueError, match="SHA-256"):
        next(dataset.open_dataset(str(oracle)).cases())


def test_schema_checked_even_with_matching_shard_hash(oracle: pathlib.Path) -> None:
    path = oracle / "data/0.parquet"
    parquet.write_table(pa.table({"case_id": ["first"]}), path)
    manifest_path = oracle / dataset.MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    manifest["subsets"]["smoke"][0].update(
        size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema"):
        next(dataset.open_dataset(str(oracle)).cases())


def test_manifest_expected_counts_checked(oracle: pathlib.Path) -> None:
    path = oracle / dataset.MANIFEST
    manifest = json.loads(path.read_bytes())
    manifest["subsets"]["smoke"][0]["positions"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected 1 / 3"):
        list(dataset.open_dataset(str(oracle)).cases())


def test_manifest_allows_minimal_reference_metadata_and_validates_logprobs_semantics(oracle: pathlib.Path) -> None:
    manifest_path = oracle / dataset.MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    manifest["score_semantics"] = "post_architecture_pre_sampling_logprobs"
    manifest["reference"] = {"tokenizer": "fixture-ids", "vocabulary_size": 3}
    manifest_path.write_text(json.dumps(manifest))

    reference = dataset.open_dataset(str(oracle))
    assert reference.score_semantics == "post_architecture_pre_sampling_logprobs"
    assert reference.metadata.tokenizer == "fixture-ids"
    assert reference.metadata.vocabulary_size == 3
    assert reference.metadata.checkpoint is None
    assert reference.metadata.configuration == {}
    # Fixture holds raw logits (not normalized logprobs), so reading cases must reject them.
    with pytest.raises(ValueError, match="reference logprobs are not normalized"):
        list(reference.cases())


def test_remote_dataset_resolves_latest_or_inline_revision(
    oracle: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved_sha = "a" * 40
    calls: list[tuple[str, str | None]] = []

    class _FakeApi:
        def dataset_info(self, *, repo_id: str, revision: str | None = None) -> object:
            calls.append((repo_id, revision))
            return type("Info", (), {"sha": resolved_sha})()

    def _fake_download(repo_id: str, filename: str, *, repo_type: str, revision: str) -> str:
        assert repo_id == "owner/remote"
        assert repo_type == "dataset"
        assert revision == resolved_sha
        return str(oracle / filename)

    monkeypatch.setattr(dataset.huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(dataset.huggingface_hub, "hf_hub_download", _fake_download)

    ref_latest = dataset.open_dataset("owner/remote")
    assert ref_latest.revision == resolved_sha
    assert calls[-1] == ("owner/remote", None)

    ref_inline = dataset.open_dataset("owner/remote@main")
    assert ref_inline.revision == resolved_sha
    assert calls[-1] == ("owner/remote", "main")

    with pytest.raises(ValueError, match="conflicting revisions"):
        dataset.open_dataset("owner/remote@main", revision="dev")
