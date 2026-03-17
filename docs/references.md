# References

Academic foundations and prior art behind moot's deliberation pipeline.

## Background

Moot builds on a growing body of research showing that structured disagreement between language models produces stronger, more reliable outputs than any single model alone. The core insight — dating back to the Delphi method (1950s) and formalized for LLMs in 2023 — is that blind generation followed by adversarial cross-examination surfaces errors that confidence alone cannot detect.

## Key Papers

### Foundational Work

**Improving Factuality and Reasoning in Language Models through Multiagent Debate**
Du, Li, Torralba, Tenenbaum, Mordatch (MIT, Google Brain). ICML 2024.
[arXiv:2305.14325](https://arxiv.org/abs/2305.14325) · [Code](https://github.com/composable-models/llm_multiagent_debate)

The "society of minds" paper. Multiple LLM instances independently answer, then exchange full responses over multiple rounds. Demonstrated that debate corrects unanimous errors — cases where all agents initially give wrong answers but converge to correct ones through cross-examination. Gains of +8-16pp across arithmetic, math reasoning, factuality, and chess.

**Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate**
Liang, He, Jiao, Wang, Wang, Wang, Yang, Shi, Tu. EMNLP 2024.
[arXiv:2305.19118](https://arxiv.org/abs/2305.19118) · [Code](https://github.com/Skytliang/Multi-Agents-Debate)

Introduced the Devil/Angel/Judge (Affirmative/Negative/Moderator) protocol. First to show that GPT-3.5 with multi-agent debate matches standalone GPT-4. Key finding: debater quality matters more than judge quality.

**From Debate to Deliberation: Structured Collective Reasoning with Typed Epistemic Acts**
Prakash. March 2026.
[arXiv:2603.11781](https://arxiv.org/abs/2603.11781)

Formalizes deliberation with 14 typed epistemic acts (propose, challenge, concede, ground, synthesize...) and a convergent algorithm guaranteeing termination. Introduces the decision packet: verdict + residual objections + minority report + reopen conditions. Excels on hidden-profile tasks requiring perspective integration.

### Failure Modes & Robustness

**Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate**
Wynn, Satija, Hadfield. ICML MAS Workshop 2025.
[arXiv:2509.05396](https://arxiv.org/abs/2509.05396)

Debate can degrade accuracy. Agents abandon correct answers through sycophantic deference. A single weak model contaminates majority-strong groups. Knowledge tasks are most vulnerable; reasoning tasks benefit more.

**Free-MAD: Consensus-Free Multi-Agent Debate**
Cui, Fu, Zhang, Wang, Zuo. 2025.
[arXiv:2509.11035](https://arxiv.org/abs/2509.11035)

Introduces anti-conformity prompting (β < 0) and score-based trajectory evaluation. Critical ablation: the decision mechanism provides +7-8pp gain; the anti-conformity prompts add only +1.25pp. How you aggregate matters more than how you debate.

**Can LLM Agents Really Debate? A Controlled Study**
Wu, Li, Li. 2025.
[arXiv:2511.07784](https://arxiv.org/abs/2511.07784)

Controlled experiment with 1,800 logic puzzles testing 6 structural factors. Dominant finding: intrinsic reasoning strength and group diversity drive debate success (β=0.600). Debate depth and confidence visibility are not significant.

### Convergence & Efficiency

**ECON: From Debate to Equilibrium**
Xie, Zhou, Cao, Niu, Liu, Han. 2025.
[arXiv:2506.08292](https://arxiv.org/abs/2506.08292)

Recasts multi-LLM coordination as an incomplete-information game seeking Bayesian Nash Equilibrium. Outperforms existing multi-LLM approaches by 11.2% on average across six benchmarks.

**iMAD: Intelligent Multi-Agent Debate for Efficient and Accurate LLM Inference**
Fan, Yoon, Ji. AAAI 2026 Oral.
[arXiv:2511.11306](https://arxiv.org/abs/2511.11306)

Selective debate triggering using a lightweight classifier. Reduces token usage by up to 92% while improving accuracy by up to 13.5%.

**ReConcile: Round-Table Conference Improves Reasoning via Consensus among Diverse LLMs**
Chen, Saha, Bansal. 2023.
[arXiv:2309.13007](https://arxiv.org/abs/2309.13007)

Confidence-weighted voting across heterogeneous LLMs. Surpasses prior baselines by up to 11.4%. Validates that model diversity is critical.

**Debate or Vote: Which Yields Better Decisions in Multi-Agent LLMs?**
Choi, Zhu, Li. 2025.
[arXiv:2508.17536](https://arxiv.org/abs/2508.17536)

Proves debate induces a martingale over agents' belief in the correct answer — meaning debate rounds alone do not systematically improve correctness. Majority voting accounts for most observed gains. Challenges the assumption that more rounds always help.

### Related Frameworks

**MALLM: Multi-Agent Large Language Models for Conversational Task-Solving**
Becker, Kaesberg et al. EMNLP 2025.
[arXiv:2410.22932](https://arxiv.org/abs/2410.22932) · [Code](https://github.com/Multi-Agent-LLMs/mallm)

Open-source framework offering 144+ unique configurations across agent personas, response generators, discussion paradigms, and decision protocols.

**Mixture-of-Agents Enhances Large Language Model Capabilities**
Wang, Wang, Athiwaratkun, Zhang, Zou. 2024.
[arXiv:2406.04692](https://arxiv.org/abs/2406.04692) · [Code](https://github.com/togethercomputer/MoA)

Layered propose-then-aggregate architecture achieving 65.1% on AlpacaEval 2.0 (vs GPT-4 Omni's 57.5%) using only open-source models.

**Consilium**
[github.com/terry-li-hm/consilium](https://github.com/terry-li-hm/consilium)

Rust CLI implementing council, Oxford debate, red team, and Socratic modes with multiple LLM providers.

## Design Principles Derived from Research

These findings directly shaped moot's architecture:

1. **Blind phase is non-negotiable.** Every paper that tests isolated vs. exposed initial generation shows anchoring bias when agents see each other early.

2. **Model diversity over debate mechanics.** Mixing Claude + GPT + Gemini provides more value than tuning round counts or debate rules within a single model family.

3. **The aggregation strategy is the most impactful component.** Trajectory-based scoring outperforms majority voting by 7-8pp. How you combine answers matters more than how you generate them.

4. **Dissent has value.** Preserving minority positions and unresolved objections (rather than forcing consensus) produces more honest, auditable outcomes.

5. **Less is more.** 1-2 debate rounds capture most of the value. Additional rounds show diminishing returns and risk conformity degradation.

## Further Reading

- Tillmann (2025). "Literature Review of Multi-Agent Debate for Problem-Solving." [arXiv:2506.00066](https://arxiv.org/abs/2506.00066)
- Yu (2025). "When AIs Judge AIs: The Rise of Agent-as-a-Judge Evaluation." [arXiv:2508.02994](https://arxiv.org/abs/2508.02994)
- Kaesberg et al. (2025). "Voting or Consensus? Decision-Making in Multi-Agent Debate." [arXiv:2502.19130](https://arxiv.org/abs/2502.19130)
