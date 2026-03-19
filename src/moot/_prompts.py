"""Prompt templates and formatting for deliberation phases."""

from __future__ import annotations

import json
import re

from moot._types import Response, Round


def format_responses(responses: tuple[Response, ...]) -> str:
    """Format responses for inclusion in prompts."""
    return "\n\n".join(f"[{r.model_id}]:\n{r.content}" for r in responses)


def format_history(history: list[Round]) -> str:
    """Format debate history for inclusion in prompts."""
    parts: list[str] = []
    for round in history:
        parts.append(f"--- {round.stage.upper()} ---")
        parts.append(format_responses(round.responses))
    return "\n\n".join(parts)


def review_prompt(original_prompt: str, responses: tuple[Response, ...]) -> str:
    """Build the Review phase prompt with anti-conformity instructions."""
    formatted = format_responses(responses)
    return (
        "You are reviewing responses to the following question:\n\n"
        f"{original_prompt}\n\n"
        "Here are the independent responses from other models:\n\n"
        f"{formatted}\n\n"
        "Critically examine each response. Identify:\n"
        "- Gaps in reasoning or evidence\n"
        "- Contradictions between responses\n"
        "- Unstated assumptions\n"
        "- Factual errors\n\n"
        "Do not seek agreement. Your role is to find weaknesses, not validate."
    )


def challenger_prompt(original_prompt: str, history: list[Round]) -> str:
    """Build the Challenge phase prompt for the designated challenger."""
    formatted = format_history(history)
    return (
        "You are the designated challenger in a structured debate.\n\n"
        f"Original question: {original_prompt}\n\n"
        f"Debate history:\n\n{formatted}\n\n"
        "Your role: Find the weakest argument in the current leading position "
        "and argue against it. Be specific. Cite evidence from the debate.\n"
        "Do not play devil's advocate superficially -- make your strongest case."
    )


def defender_prompt(challenger_response: str) -> str:
    """Build the Challenge phase prompt for defenders."""
    return (
        "A challenger has raised the following objection:\n\n"
        f"{challenger_response}\n\n"
        "Defend your position or concede if the objection is valid.\n"
        "Be honest -- conceding a valid point strengthens the final outcome."
    )


def converge_prompt(original_prompt: str, history: list[Round]) -> str:
    """Build the Converge phase prompt for scored/judge strategies."""
    formatted = format_history(history)
    return (
        "You are synthesizing a structured debate into a final verdict.\n\n"
        f"Original question: {original_prompt}\n\n"
        f"Full debate transcript:\n\n{formatted}\n\n"
        "Evaluate how each position evolved through the debate. "
        "Positions that survived challenge carry more weight than "
        "positions that were abandoned or weakened.\n\n"
        "Respond in JSON:\n"
        '{"decision": "...", "confidence": 0.0-1.0, "dissents": ["..."]}'
    )


def vote_prompt(original_prompt: str, history: list[Round]) -> str:
    """Build the Converge phase prompt for voting strategies."""
    formatted = format_history(history)
    return (
        "Based on this structured debate, cast your final vote.\n\n"
        f"Original question: {original_prompt}\n\n"
        f"Debate transcript:\n\n{formatted}\n\n"
        "Respond with ONLY your final answer in a few words. "
        "No explanation, no reasoning."
    )


def parse_verdict_json(text: str) -> dict[str, object]:
    """Parse verdict JSON from LLM output. Handles markdown code blocks."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    data = json.loads(cleaned)

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")

    required = {"decision", "confidence", "dissents"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    if not isinstance(data["decision"], str):
        raise TypeError("'decision' must be a string")
    if not isinstance(data["confidence"], (int, float)):
        raise TypeError("'confidence' must be a number")
    if not isinstance(data["dissents"], list):
        raise TypeError("'dissents' must be a list")

    return data
