"""Read selected trainer logits from a local directory or pinned Hugging Face dataset."""

import dataclasses
import hashlib
import pathlib
import re
from collections.abc import Iterator
from typing import Annotated, Literal

import huggingface_hub
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pydantic
from pyarrow import parquet

from beam_verifier.token_parity import metrics

MANIFEST = "oracle.json"


class ReferenceMetadata(pydantic.BaseModel):
    """Tokenizer constraints and optional informative metadata from the oracle producer."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True, str_min_length=1, allow_inf_nan=False)

    tokenizer: str
    vocabulary_size: pydantic.PositiveInt
    checkpoint: str | None = None
    padded_entries: str | None = None
    producer_revision: str | None = None
    configuration: dict[str, pydantic.JsonValue] = pydantic.Field(default_factory=dict)
    position_selection: str | None = None
    input_provenance: str | None = None
    input_license: str | None = None


class Shard(pydantic.BaseModel):
    """Size, integrity and coverage of one case-aligned Parquet shard."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    path: Annotated[str, pydantic.Field(pattern=r"^data/([A-Za-z0-9_-]+/)*([A-Za-z0-9_-]+\.)+parquet$")]
    sha256: Annotated[str, pydantic.Field(pattern="^[0-9a-f]{64}$")]
    size_bytes: pydantic.PositiveInt
    cases: pydantic.PositiveInt
    positions: pydantic.PositiveInt


class Manifest(pydantic.BaseModel):
    """Versioned metadata stored alongside standard Parquet files."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
    score_dtype: Literal["float32"]
    score_semantics: Literal["post_architecture_pre_sampling_logits", "post_architecture_pre_sampling_logprobs"]
    vocabulary_order: Literal["ascending_token_id_from_zero"]
    reference: ReferenceMetadata
    subsets: dict[str, list[Shard]]


def arrow_schema(vocabulary_size: int) -> pa.Schema:
    """Return the on-disk schema for one complete frozen sequence per row."""
    return pa.schema(
        [
            ("case_id", pa.string()),
            ("input_ids", pa.list_(pa.int32())),
            ("prompt_length", pa.int32()),
            ("scored_positions", pa.list_(pa.int32())),
            ("reference_logits", pa.list_(pa.list_(pa.float32(), vocabulary_size))),
            ("category", pa.string()),
        ]
    )


@dataclasses.dataclass
class Case:
    """One frozen input, its selected causal rows and full reference distributions."""

    case_id: str
    input_ids: list[int]
    prompt_length: int
    scored_positions: list[int]
    reference_logits: npt.NDArray[np.float32]
    category: str | None = None

    def validate(self, vocabulary_size: int) -> None:
        """Check token support, causal alignment, score shape, dtype and finiteness."""
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be a non-empty string")
        if not isinstance(self.input_ids, list) or not all(
            type(token) is int and 0 <= token < vocabulary_size for token in self.input_ids
        ):
            raise ValueError(f"{self.case_id}: input_ids must contain integer IDs in the declared vocabulary")
        length = len(self.input_ids)
        if type(self.prompt_length) is not int or not 0 <= self.prompt_length <= length:
            raise ValueError(f"{self.case_id}: prompt_length must be a boundary in [0, N]")
        positions = self.scored_positions
        if (
            not isinstance(positions, list)
            or not positions
            or not all(type(pos) is int and 0 <= pos < length - 1 for pos in positions)
            or positions != sorted(set(positions))
        ):
            raise ValueError(f"{self.case_id}: scored_positions must be distinct ascending causal rows in [0, N-2]")
        logits = self.reference_logits
        if (
            not isinstance(logits, np.ndarray)
            or logits.dtype != np.float32
            or logits.shape != (len(positions), vocabulary_size)
        ):
            raise ValueError(
                f"{self.case_id}: reference logits must be float32 with shape {(len(positions), vocabulary_size)}"
            )
        if not np.isfinite(logits).all():
            raise ValueError(f"{self.case_id}: reference logits contain nonfinite scores")
        if self.category is not None and not isinstance(self.category, str):
            raise ValueError(f"{self.case_id}: category must be a string or null")


def _sha256(path: pathlib.Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_shard(path: pathlib.Path, vocabulary_size: int) -> Iterator[Case]:
    with parquet.ParquetFile(path) as source:
        if not source.schema_arrow.equals(arrow_schema(vocabulary_size)):
            raise ValueError(f"{path.name}: Parquet schema disagrees with oracle.json")
        for batch in source.iter_batches(batch_size=1):
            logits = batch.column("reference_logits")[0]
            if not logits.is_valid or logits.values.null_count:
                raise ValueError(f"{path.name}: null reference logit rows")
            values = logits.values.flatten()
            if values.null_count:
                raise ValueError(f"{path.name}: null reference logit values")
            case = Case(
                case_id=batch.column("case_id")[0].as_py(),
                input_ids=batch.column("input_ids")[0].as_py(),
                prompt_length=batch.column("prompt_length")[0].as_py(),
                scored_positions=batch.column("scored_positions")[0].as_py(),
                reference_logits=values.to_numpy().reshape(-1, vocabulary_size),
                category=batch.column("category")[0].as_py(),
            )
            case.validate(vocabulary_size)
            yield case


@dataclasses.dataclass
class ReferenceDataset:
    """A selected subset with immutable identity and lazy, integrity-checked cases."""

    revision: str
    metadata: ReferenceMetadata
    shards: list[Shard]
    root: pathlib.Path
    repo_id: str | None
    score_semantics: Literal["post_architecture_pre_sampling_logits", "post_architecture_pre_sampling_logprobs"] = (
        "post_architecture_pre_sampling_logits"
    )

    @property
    def expected_cases(self) -> int:
        return sum(shard.cases for shard in self.shards)

    @property
    def expected_positions(self) -> int:
        return sum(shard.positions for shard in self.shards)

    @property
    def size_bytes(self) -> int:
        return sum(shard.size_bytes for shard in self.shards)

    def cases(self) -> Iterator[Case]:
        """Fetch and validate one shard at a time and yield one case at a time."""
        seen: set[str] = set()
        for shard in self.shards:
            path = self.root / shard.path
            if self.repo_id is not None:
                path = pathlib.Path(
                    huggingface_hub.hf_hub_download(
                        self.repo_id, shard.path, repo_type="dataset", revision=self.revision
                    )
                )
            if path.stat().st_size != shard.size_bytes or _sha256(path) != shard.sha256:
                raise ValueError(f"{shard.path}: shard size or SHA-256 disagrees with oracle.json")
            count = 0
            positions = 0
            for case in _read_shard(path, self.metadata.vocabulary_size):
                if case.case_id in seen:
                    raise ValueError(f"duplicate case_id {case.case_id!r}")
                seen.add(case.case_id)
                count += 1
                positions += len(case.scored_positions)
                if count > shard.cases or positions > shard.positions:
                    raise ValueError(f"{shard.path}: coverage exceeds declared case or position count")
                if self.score_semantics == "post_architecture_pre_sampling_logprobs":
                    metrics.validate_logprobs(case.reference_logits, label="reference")
                yield case
            if (count, positions) != (shard.cases, shard.positions):
                raise ValueError(
                    f"{shard.path}: completed {count} cases / {positions} positions, expected {shard.cases} / {shard.positions}"
                )


def _resolve_hub_revision(repo_id: str, revision: str | None) -> str:
    """Resolves a Hub dataset revision to an immutable 40-character commit SHA."""
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    info = huggingface_hub.HfApi().dataset_info(repo_id=repo_id, revision=revision)
    if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise ValueError(f"could not resolve commit SHA for Hugging Face dataset {repo_id!r}")
    return info.sha


def open_dataset(source: str, *, revision: str | None = None, subset: str = "smoke") -> ReferenceDataset:
    """Load the manifest before fetching the named subset's Parquet files.

    Args:
        source: Local dataset directory or Hugging Face dataset ID (`<org>/<repo>[@<rev>]`).
        revision: Optional Hugging Face dataset revision (commit SHA, branch, or tag).
            When omitted for a Hub dataset, resolves and records the latest commit SHA.
        subset: Named subset in the manifest.

    Returns:
        The selected dataset, including expected coverage and download size.
    """
    root = pathlib.Path(source).expanduser()
    if root.is_dir():
        if revision is not None:
            raise ValueError("local dataset identity is its manifest SHA-256; omit --revision")
        data = (root / MANIFEST).read_bytes()
        resolved = f"sha256:{hashlib.sha256(data).hexdigest()}"
        repo_id = None
    else:
        repo_part, sep, inline_rev = source.partition("@")
        if sep and inline_rev:
            if revision is not None and revision != inline_rev:
                raise ValueError(f"conflicting revisions: {inline_rev!r} in dataset and {revision!r} in --revision")
            revision = inline_rev
        repo_id = repo_part
        parts = repo_id.strip("/").split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"expected an existing local directory or a Hugging Face dataset ID <org>/<repo>[@<rev>], got {source!r}"
            )
        resolved = _resolve_hub_revision(repo_id, revision)
        manifest_path = pathlib.Path(
            huggingface_hub.hf_hub_download(repo_id, MANIFEST, repo_type="dataset", revision=resolved)
        )
        root = manifest_path.parent
        data = manifest_path.read_bytes()
    manifest = Manifest.model_validate_json(data)
    shards = manifest.subsets.get(subset)
    if not shards:
        raise ValueError(f"unknown or empty subset {subset!r}; available: {', '.join(manifest.subsets)}")
    if len({shard.path for shard in shards}) != len(shards):
        raise ValueError(f"subset {subset!r} repeats a shard path")
    return ReferenceDataset(resolved, manifest.reference, shards, root, repo_id, manifest.score_semantics)
