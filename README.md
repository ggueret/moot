# moot

**Structured debate for LLMs.** A composable framework that orchestrates adversarial deliberation between language models to produce stronger, validated decisions.

*Consensus must be earned.*

[![PyPI](https://img.shields.io/pypi/v/moot)](https://pypi.org/project/moot/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Pre-release.** The API surface is defined but not yet implemented. See the [Roadmap](ROADMAP.md) for progress.

---

## Why moot?

A single LLM gives you one perspective. It may be confident, fluent, and wrong.

Single-agent pipelines suffer from reasoning shortcuts, hidden assumptions, anchoring bias, and hallucinated facts — all invisible without cross-examination.

Moot fixes this by making models **argue**. Instead of trusting one answer, you submit a question to multiple models, let them critique each other's reasoning, and converge on the strongest position through structured adversarial rounds.

This isn't prompt chaining or cooperative agents passing work down a pipeline. Moot is **adversarial by design** — models are incentivized to find flaws in each other's arguments, not to agree.

```
One model:    prompt → answer
Moot:         prompt → independent answers → cross-critique → challenge → verdict
```

Use it for any decision that benefits from multiple perspectives: naming, architecture reviews, implementation plans, code review, risk assessment.

## Design principles

1. **Strict isolation.** Initial phases are blind to prevent early-token anchoring and peer-pressure bias.
2. **Model agnostic.** Unified `provider/model` interface for OpenAI, Anthropic, Google, and local providers (Ollama, vLLM).
3. **Traceable deliberation.** Every critique, pivot, and concession is logged for full auditability and debugging.
4. **Zero-overhead composability.** Swap protocols, phases, and convergence strategies with a single line of code.

## The deliberation pipeline

**Stage 1 — Blind.** Each model receives the same prompt and responds independently. No model sees another's output. This prevents anchoring bias and maximizes diversity of thought.

**Stage 2 — Review.** All blind responses are shared. Each model reviews the full set and identifies gaps, contradictions, weak reasoning, and unstated assumptions.

**Stage 3 — Challenge.** Models engage in structured adversarial rounds. A challenger is selected to argue against the emerging consensus. Models must defend or concede their positions with evidence.

**Stage 4 — Converge.** Surviving arguments are scored by trajectory — tracking how positions evolved through debate — and synthesized into a final verdict. Alternatively, a judge model, vote, or custom function can be used.

## Quick start

```bash
pip install moot
```

```python
import moot

session = moot.Session(
    models=[
        moot.Model("anthropic/claude-sonnet-4-6"),
        moot.Model("openai/gpt-4.1"),
        moot.Model("google/gemini-3.1-pro"),
    ],
    judge="anthropic/claude-opus-4-6",
)

verdict = session.deliberate(
    "We need a name for a Python library that validates email addresses. "
    "Suggest the best name and explain why."
)

print(verdict.decision)      # The final synthesized answer
print(verdict.confidence)    # Consensus strength (0.0 - 1.0)
print(verdict.dissents)      # Unresolved disagreements
```

### Accessing the deliberation trace

```python
for round in verdict.trace:
    print(f"── {round.stage} ──")
    for response in round.responses:
        print(f"  [{response.model_id}] {response.summary}")
```

## Composability

Moot is a framework, not a product. Every stage of the protocol is pluggable.

### Custom protocols

```python
from moot import Protocol, phases

protocol = Protocol(
    phases=[
        phases.Blind(),
        phases.Review(),
        phases.Challenge(rounds=3, challenger="rotating"),
        phases.Converge(strategy="majority-vote"),
    ]
)

verdict = session.deliberate("Which database for this use case?", protocol=protocol)
```

### Convergence strategies

| Strategy | Description |
|---|---|
| `scored` | Trajectory-based scoring — weights how positions evolve across rounds (default) |
| `judge` | A designated model synthesizes the final verdict |
| `majority-vote` | Models vote, majority wins |
| `unanimous` | All models must agree or the debate continues |
| `custom` | Provide your own `Callable[[list[Round]], Verdict]` |

### Custom judges

```python
def my_judge(rounds: list[moot.Round]) -> moot.Verdict:
    # Implement your own convergence logic
    # Access all arguments, scores, and model responses
    ...

session = moot.Session(
    models=[...],
    judge=my_judge,
)
```

### Provider-agnostic

Moot doesn't call LLM APIs directly. It uses a provider interface that you can implement for any backend:

```python
from moot import Provider

class MyProvider(Provider):
    def complete(self, prompt: str, model: str) -> str:
        # Route to your own API, local model, or custom backend
        ...

session = moot.Session(
    models=[moot.Model("my-model", provider=MyProvider())],
)
```

Built-in providers (planned): `OpenAIProvider`, `AnthropicProvider`, `GoogleProvider`, `OpenRouterProvider`, `OllamaProvider`.

## Comparison with existing tools

| | moot | Consilium | MAD | LLM Council |
|---|---|---|---|---|
| **Type** | Framework / library | CLI tool | Research paper | Prototype |
| **Composable** | Yes — pluggable phases, judges, providers | No — fixed modes | No | Limited |
| **Multi-provider** | Yes — unified `provider/model` format | Yes (5+ providers) | Single-model | OpenRouter |
| **Audit trail** | Full trace of every round | Basic logs | None | None |
| **Embeddable** | `pip install moot` | Standalone binary | Academic code | Web app |
| **Use case** | Build deliberation into your tools | Interactive queries | Experiments | Demos |
