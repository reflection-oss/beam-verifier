![logo](beam_verifier/assets/beam-logo.png)

# Beam Verifier

Choose a check for your deployment.

| Command | What it checks | Endpoint |
| --- | --- | --- |
| [`verify`](#verify) | Request handling, streaming, tool calls and structured output | OpenAI-compatible chat, or individual parser, formatter and completions routes |
| [`eval`](#eval) | Benchmark scores on GPQA Diamond, AIME 2026 and SWE-bench Pro | OpenAI-compatible chat |
| [`token-parity`](#token-parity) | Full next-token distributions against a fixed reference | [SGLang, vLLM or dense scoring](#score-formats) |

See [Install](#install) to get started and [Results](#results) to read saved runs.
Run `beam-verifier --help` for the command list.

## Install

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv tool install beam-verifier
beam-verifier list-datasets   # confirms the install; no endpoint needed
```

Coding benchmarks use local Docker sandboxes by default. For remote sandboxes,
install the Daytona extra: `uv tool install 'beam-verifier[daytona]'`.

If your endpoint requires authentication, set `REFLECTION_API_KEY` in your
environment, or pass `--api-key`.

## Verify

Runs the functional suites against `/v1/chat/completions`: parameter
acceptance, request validation, chat, tool calling, structured output,
`tool_choice`, multi-turn, and streaming. Every case is expected to pass on a
sane Beam endpoint: the expected result is 100%.

```bash
beam-verifier verify --base-url http://localhost:8000/v1 --model-name my-model

# Narrow to one suite and stop at the first failure.
beam-verifier verify --base-url http://localhost:8000/v1 --model-name my-model \
  -k tool_protocol -x
# --model-kwargs forwards request options to the endpoint.
beam-verifier verify --base-url http://localhost:8000/v1 --model-name my-model \
  --model-kwargs temperature=0
```

> [!NOTE]
> Setting `temperature=0` can help you ensure correctness in a repeatable way

`--parse-url`, `--format-url`, and `--completions-url` add optional suites
that check raw Harmony parsing, chat-template formatting, and raw completions
directly, without going through chat. See the
[developer docs](https://developers.reflection.ai/beam-verifier#optional-tests)

## Eval

Reproduces benchmark numbers — GPQA-Diamond, AIME,
SWE-bench Pro — in their pre-defined settings, so a run is comparable to the
published score. All presets are overridable.

Here are the target scores on each dataset
([model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B#benchmark-results)):


| Model | GPQA-Diamond | AIME 2026 | SWE-bench Pro v1 |
| ----- | ------------ | --------- | --------------- |
| Beam  | 90.6%        | 97.7%     | 66.1%           |


```bash
beam-verifier eval --base-url https://model.example.com/v1 --model-name my-model \
  --parallel-tasks 8
```

Without a dataset name, `eval` runs all three benchmarks. SWE-bench Pro
score reproduction is still **unverified**.

SWE-bench Pro (`swebench-pro`)
runs through [Harbor](https://github.com/harbor-framework/harbor) with
[Mirror](https://github.com/reflection-oss/mirror) as the agent. It runs
against local Docker by default, which is fine to get started, but
[Daytona](https://www.daytona.io) is recommended for scale: it runs task
sandboxes remotely, so concurrency is not limited by your host machine's
resources.

```bash
# Local Docker sandboxes (default).
beam-verifier eval swebench-pro \
  --base-url https://model.example.com/v1 --model-name my-model

# use Daytona, recommended for scale.
uv tool install 'beam-verifier[daytona]'
export DAYTONA_API_KEY=...
beam-verifier eval swebench-pro --sandbox daytona \
  --base-url https://model.example.com/v1 --model-name my-model \
  --parallel-tasks 8

# --host-model-proxy spins a model proxy on the host, to allow connectivity for a protected endpoint from the remote sandboxes.
export REFLECTION_API_KEY=...
beam-verifier eval swebench-pro --sandbox daytona --host-model-proxy \
  --base-url https://model.example.com/v1 --model-name my-model \
  --parallel-tasks 8
```

Mirror is operating inside the task container, sending requests to the
endpoint from there. The endpoint must be reachable from there. Direct
connections require an unauthenticated endpoint. Use `--host-model-proxy`
with `--sandbox daytona` for authenticated endpoints, or when the endpoint
is reachable only from the host — it relays model requests through a local
proxy, so the sandbox never sees the credential. Local Docker does not
support `--host-model-proxy`. See the
[developer docs](https://developers.reflection.ai/beam-verifier#evaluate-your-endpoint) for how to
set it up, along with the full detail on tuning generation settings, Mirror,
and sandbox/Daytona options.

A run can be resumed from where it left off; the dataset list and
`--base-url` / `--model-name` are fixed to the saved run and the API key must
be supplied again:

```bash
beam-verifier eval --resume .runs/<run-directory> \
  --base-url https://model.example.com/v1 --model-name my-model
```



## Token parity

`beam-verifier token-parity` compares full next-token distributions at fixed
prefixes using teacher forcing. Lower **KL(reference ‖ deployment)** means
closer agreement on those prefixes. The [report](#results) gives measurements
without imposing a pass/fail threshold.

Use a [reference dataset](beam_verifier/token_parity/README.md)
for the same checkpoint and tokenizer. The examples use the default `smoke`
subset from a local directory containing `oracle.json`. For a Hugging Face
dataset, use `--dataset "$DATASET_ID"` with an `org/repo` ID.

### Score formats

HTTP examples for [SGLang](beam_verifier/token_parity/README.md#sglang) ·
[vLLM](beam_verifier/token_parity/README.md#vllm) ·
[Dense](beam_verifier/token_parity/README.md#dense)

Choose the format your endpoint supports and pass its exact URL. The verifier
expects logprobs by default. Use `--score-representation logits` only when a
vLLM or dense endpoint already returns raw logits.

#### SGLang

The `/generate` endpoint must support `token_ids_logprob_rows` and return
the original prompt token IDs.

```bash
beam-verifier token-parity --score-format sglang \
  --score-url http://localhost:8000/generate \
  --model-name demo --dataset ./oracle
```

#### vLLM

Start vLLM with `--max-logprobs -1`. It returns scores for every prompt
position after the first, so large requests may need a longer timeout.

```bash
beam-verifier token-parity --score-format vllm \
  --score-url http://localhost:8000/v1/completions \
  --model-name demo --dataset ./oracle --timeout 1800
```

#### Dense

```bash
beam-verifier token-parity --score-format dense \
  --score-url http://localhost:8000/score \
  --model-name demo --dataset ./oracle --score-representation logits
```

## Results

By default the verifier saves runs under `.runs/` at the package root when
it can locate one, or in the current directory otherwise.

**Verify and eval** write `run.json`. Inspect the latest such run or pass
a specific run directory to either command.

```bash
beam-verifier view
beam-verifier report -o report.html
```

**Token parity** writes two files directly in the run directory.

- `kl.json` records the reference metadata, dataset revision, scoring format, coverage,
  per-case summaries, overall mean, p99 and maximum KL in nats, and exact top-1 agreement.
- `positions.jsonl` records the case ID, logit position, next token ID, prefix
  length, KL, top-1 token IDs, and top-1 agreement for each completed position.

The verifier pools all scored positions. It linearly interpolates p99 at
zero-based rank `0.99 × (n − 1)` and groups prefix lengths into 1–128,
129–1,024 and 1,025+ tokens. An incomplete measurement exits unsuccessfully
and records the error and available coverage in `kl.json`.
