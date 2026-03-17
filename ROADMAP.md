# Roadmap

## v0.1 — Foundation

- [x] Project skeleton with typed API surface
- [ ] Reclaim `moot` package name on PyPI ([#1](https://github.com/ggueret/moot/issues/1))
- [ ] Implement `Provider` protocol with OpenAI and Anthropic backends
- [ ] Implement Blind phase (parallel independent generation)
- [ ] Implement Review phase (cross-examination with anti-conformity prompting)
- [ ] Implement Challenge phase (adversarial rounds, rotating challenger)
- [ ] Implement Converge phase with trajectory-based scoring (default) and judge strategies
- [ ] End-to-end `Session.deliberate()` working with real providers
- [ ] Full deliberation trace in `Verdict`

## v0.2 — MCP Server

- [ ] MCP server exposing `deliberate` tool (prompt + config → Verdict JSON)
- [ ] MCP `configure` tool for default models and providers
- [ ] MCP resource for deliberation trace
- [ ] Async support (`Session.adeliberate()`)
- [ ] Google and OpenRouter provider backends
- [ ] Ollama provider for local models

## v0.3 — Robustness

- [ ] Decision packet output: residual objections, minority report, reopen conditions
- [ ] Simplified typed response categories (propose, challenge, concede, ground, synthesize)
- [ ] Confidence-weighted scoring

## v0.3 — Efficiency

- [ ] Debate gate: `should_debate()` pre-filter to skip deliberation when initial agreement is high
- [ ] Task-type aware defaults (reasoning vs knowledge tasks)
- [ ] Token budget management (`max_tokens` constraint on the pipeline)
- [ ] Response summarization for 5+ agents (avoid context overflow)

## Future

- [ ] Streaming support for real-time deliberation traces
- [ ] Multi-criteria scoring with configurable rubrics
- [ ] Forced fallback cascade for guaranteed termination (outranking → minimax regret → satisficing)
- [ ] CLI interface

## Research

The design is informed by recent academic work on multi-agent deliberation. See [docs/references.md](docs/references.md) for the full list.
