"""Small local datasets for the reader and CLI tests."""

import hashlib
import pathlib

import pyarrow as pa
import pytest
from pyarrow import parquet

from beam_verifier.token_parity import dataset


@pytest.fixture
def oracle(tmp_path: pathlib.Path, cases: list[dataset.Case]) -> pathlib.Path:
    """Write the test module's cases as one tiny Parquet shard each."""
    root = tmp_path / "oracle"
    (root / "data").mkdir(parents=True)
    vocab_size = cases[0].reference_logits.shape[1]
    shards = []
    for index, case in enumerate(cases):
        path = root / f"data/{index}.parquet"
        row = vars(case) | {"reference_logits": case.reference_logits.tolist()}
        parquet.write_table(pa.Table.from_pylist([row], schema=dataset.arrow_schema(vocab_size)), path)
        shards.append(
            dataset.Shard(
                path=path.relative_to(root).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size,
                cases=1,
                positions=len(case.scored_positions),
            )
        )
    manifest = dataset.Manifest(
        schema_version=1,
        score_dtype="float32",
        score_semantics="post_architecture_pre_sampling_logits",
        vocabulary_order="ascending_token_id_from_zero",
        reference=dataset.ReferenceMetadata(
            checkpoint="fixture-v1",
            tokenizer="fixture-ids",
            vocabulary_size=vocab_size,
            padded_entries="none",
            producer_revision="fixture-v1",
            configuration={},
            position_selection="first and last continuation tokens",
            input_provenance="synthetic",
            input_license="CC0",
        ),
        subsets={"smoke": shards},
    )
    (root / dataset.MANIFEST).write_text(manifest.model_dump_json())
    return root
