# Teacher-forced reference dataset, version 1

Each case pairs a fixed sequence of token IDs with a reference model's
next-token distribution (from a serving deployment or native trainer) at
selected positions. Choose the dataset with `--dataset`.

- **Hugging Face Hub** — Pass `<org>/<repo>` (optionally pinned with `@<rev>` or `--revision`). When omitted, the verifier resolves and records the latest 40-character commit SHA in `kl.json`.
- **Local directory** — Pass the directory containing `oracle.json` and omit `--revision`. The verifier records the manifest's SHA-256 automatically.

## Parquet rows

Each Parquet row holds one case. Position `i` uses `input_ids[:i + 1]` to
predict `input_ids[i + 1]`. For a prompt of length `P > 0`, the first
continuation token is predicted at position `P - 1`.

For example, with prompt `[4, 7]` and full input `[4, 7, 9, 2]`, positions
`[1, 2]` predict tokens `9` and `2`.

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `case_id` | string | Stable ID unique within the subset |
| `input_ids` | list of int32 | All `N` tokens in the sequence |
| `prompt_length` | int32 | Number of prompt tokens |
| `scored_positions` | list of int32 | One or more distinct, ascending indices from `0` through `N - 2` |
| `reference_logits` | list of fixed-size lists of float32 | One vector of length `vocabulary_size` per position, in the same order |
| `category` | nullable string | Required column. Use a label such as `code` or `null` for no grouping. |

## Manifest (`oracle.json`)

| Required field | Value |
| --- | --- |
| `schema_version` | `1` |
| `score_dtype` | `float32` |
| `score_semantics` | `post_architecture_pre_sampling_logits` or `post_architecture_pre_sampling_logprobs` |
| `vocabulary_order` | `ascending_token_id_from_zero` |
| `reference` | Object with required `tokenizer` and `vocabulary_size`, plus optional informative metadata |
| `subsets` | Map from each subset name to an ordered list of Parquet shards |

<details>
<summary>Fields in <code>reference</code> and each shard</summary>

| Field in `reference` | Requirement | What to record |
| --- | --- | --- |
| `tokenizer` | Required | Immutable tokenizer identifier |
| `vocabulary_size` | Required | Number of scores per vector |
| `checkpoint` | Optional | Reference checkpoint or served model identifier |
| `padded_entries` | Optional | How the output head handles padding |
| `producer_revision` | Optional | Revision of the code that recorded the reference |
| `configuration` | Optional | JSON object with model and recording settings |
| `position_selection` | Optional | How scored positions were chosen |
| `input_provenance`, `input_license` | Optional | Source and license of the inputs |

Keep credentials, private paths and internal diagnostics out of published datasets.

| Field in each shard | What to record |
| --- | --- |
| `path` | Relative Parquet path under `data/`, such as `data/smoke/part.000.parquet` |
| `size_bytes`, `sha256` | File size in bytes and lowercase SHA-256 digest |
| `cases`, `positions` | Expected counts of cases and scored positions |

</details>

## Endpoint scoring

The verifier sends a JSON POST to `--score-url`. On success, return HTTP 200
with one JSON object. Echo the input IDs unchanged and include a finite score
for every vocabulary ID, including padding. Return scores after model
transformations and before sampling adjustments.

| `--score-format` | Positions returned | Row for position `i` | `--score-representation` |
| --- | --- | --- | --- |
| [`sglang`](#sglang) | Selected only | Prompt row `i + 1` | `logprobs` |
| [`vllm`](#vllm) | All from `0` through `N - 2` | Prompt row `i + 1` | `logprobs` or `logits` |
| [`dense`](#dense) | Selected only | In request order | `logprobs` or `logits` |

The verifier expects natural-log probabilities by default. Set
`--score-representation logits` only if the endpoint already returns raw logits.
The verifier rejects logprob rows where `abs(logsumexp(row)) > 1e-5`.
This tolerance checks normalization only. There is no KL pass/fail threshold.
It normalizes accepted rows and computes **KL(reference ‖ deployment)** in
nats using FP64 alongside exact **top-1 agreement**.

Optional `--model-kwargs` fields in `extra_body` go into each request.
`extra_headers` are sent as HTTP headers and omitted from saved reports.
Use `--configuration dtype=bf16` to record a setting only in the report.

The examples use a two-token vocabulary, input `[0, 1, 1, 0]` and
[scored positions](#parquet-rows) `[0, 2]`.

### SGLang

**Scoring request** · `POST /generate`

The deployment's output vocabulary must match `reference.vocabulary_size` in
`oracle.json`. An empty list skips scoring a position while retaining the token
in context. The URL selects the model. To route requests to data-parallel rank
0, append `--model-kwargs 'extra_body={routed_dp_rank: 0}'` to the command.

```json
{
  "input_ids": [0, 1, 1, 0],
  "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
  "return_logprob": true,
  "return_prompt_token_ids": true,
  "logprob_start_len": 0,
  "token_ids_logprob_rows": [[0, 1], [], [0, 1]]
}
```

**Response**

Rows 1 and 3 contain `[logprob, token_id, text]` triples for positions 0 and 2.
Row 0 is `null`. Skipped rows can be `[]` or `null`.

```json
{
  "prompt_token_ids": [0, 1, 1, 0],
  "meta_info": {
    "input_token_ids_logprobs": [
      null,
      [[-1.38629436, 0, null], [-0.28768207, 1, null]],
      [],
      [[-0.28768207, 0, null], [-1.38629436, 1, null]]
    ]
  }
}
```

### vLLM

**Request** · `POST /v1/completions`

Start vLLM with `--max-logprobs -1`. The verifier defaults match the server's
`--logprobs-mode raw_logprobs`. If you start vLLM with `--logprobs-mode raw_logits`,
pass `--score-representation logits` to the verifier.
With priority scheduling enabled, you can append
`--model-kwargs 'extra_body={priority: 3}'` to the command.

```json
{
  "model": "demo",
  "prompt": [0, 1, 1, 0],
  "prompt_logprobs": -1,
  "max_tokens": 1,
  "add_special_tokens": false,
  "return_token_ids": true,
  "temperature": 1.0
}
```

**Response**

Return one choice with scores keyed by token ID. The verifier checks every
row after the initial `null`, selects rows 1 and 3 and ignores the generated token.

```json
{
  "model": "demo",
  "choices": [{
    "prompt_token_ids": [0, 1, 1, 0],
    "prompt_logprobs": [
      null,
      {"0": {"logprob": -1.38629436}, "1": {"logprob": -0.28768207}},
      {"0": {"logprob": -0.69314718}, "1": {"logprob": -0.69314718}},
      {"0": {"logprob": -0.28768207}, "1": {"logprob": -1.38629436}}
    ]
  }]
}
```

A prompt of `N` tokens requires `(N - 1) × V` scores for vocabulary size `V`.
Check memory, timeouts and proxy response limits for large prompts.

### Dense

**Request** · `POST /score`

Send the full sequence and the zero-based positions to score.

```json
{
  "model": "demo",
  "input_ids": [0, 1, 1, 0],
  "scored_positions": [0, 2]
}
```

**Response**

Echo the model, input IDs and positions. Return one vector per requested
position in order. Each `scores[r][j]` is the score for token ID `j` at
`scored_positions[r]`. The `representation` must match `--score-representation`.
An optional `metadata` object records deployment details.

```json
{
  "model": "demo",
  "input_ids": [0, 1, 1, 0],
  "scored_positions": [0, 2],
  "vocabulary_order": "ascending_token_id_from_zero",
  "score_semantics": "post_architecture_pre_sampling",
  "representation": "logits",
  "scores": [[0.0, 1.09861229], [1.09861229, 0.0]]
}
```
