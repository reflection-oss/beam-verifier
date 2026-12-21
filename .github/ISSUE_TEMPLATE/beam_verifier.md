---
name: beam-verifier issue
about: Report a bug, request a feature, or propose longer-term work for beam-verifier
title: ''
labels: ''
assignees: ''

---

### Summary
What is this about? (bug, flake, gap, idea, or longer-running work)

---

### Command / repro (if applicable)
The exact command you ran, with any API keys redacted:

```bash
beam-verifier ...
```

Relevant output, stack trace, or report excerpt:

```
paste here
```

---

### Where does this touch? (optional)
(check any that apply)
- [ ] `verify` — functional tests (parameter acceptance, validation, chat, tool calling, structured output, `tool_choice`, multi-turn, streaming)
- [ ] `eval` — GPQA Diamond / AIME 2026 / SWE-bench Pro
- [ ] `token-parity` — reference datasets, scoring endpoints and KL reports
- [ ] Raw parsing/formatting suites (`--parse-url`, `--format-url`, `--completions-url`)
- [ ] CLI / reporting / run resume
- [ ] Other

---

### Environment (optional)
- `beam-verifier` version (`uv tool list` or `pip show beam-verifier`):
- Python version:
- OS:
