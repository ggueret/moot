"""Tests for prompt templates."""

from moot._types import Response, Round


class TestFormatResponses:
    def test_single_response(self):
        from moot._prompts import format_responses
        responses = (Response(model_id="a/m1", content="Hello"),)
        result = format_responses(responses)
        assert "[a/m1]:" in result
        assert "Hello" in result

    def test_multiple_responses(self):
        from moot._prompts import format_responses
        responses = (
            Response(model_id="a/m1", content="First"),
            Response(model_id="b/m2", content="Second"),
        )
        result = format_responses(responses)
        assert "[a/m1]:" in result
        assert "[b/m2]:" in result
        assert result.index("First") < result.index("Second")


class TestFormatHistory:
    def test_single_round(self):
        from moot._prompts import format_history
        history = [Round(stage="blind", responses=(Response(model_id="a/m1", content="Answer"),))]
        result = format_history(history)
        assert "BLIND" in result
        assert "Answer" in result

    def test_multiple_rounds(self):
        from moot._prompts import format_history
        history = [
            Round(stage="blind", responses=(Response(model_id="a/m1", content="X"),)),
            Round(stage="review", responses=(Response(model_id="a/m1", content="Y"),)),
        ]
        result = format_history(history)
        assert result.index("BLIND") < result.index("REVIEW")


class TestReviewPrompt:
    def test_includes_original_prompt(self):
        from moot._prompts import review_prompt
        responses = (Response(model_id="a/m1", content="Answer"),)
        result = review_prompt("What is X?", responses)
        assert "What is X?" in result

    def test_includes_all_responses(self):
        from moot._prompts import review_prompt
        responses = (
            Response(model_id="a/m1", content="First"),
            Response(model_id="b/m2", content="Second"),
        )
        result = review_prompt("Q?", responses)
        assert "First" in result
        assert "Second" in result

    def test_anti_conformity(self):
        from moot._prompts import review_prompt
        responses = (Response(model_id="a/m1", content="X"),)
        result = review_prompt("Q?", responses)
        assert "Do not seek agreement" in result


class TestChallengerPrompt:
    def test_includes_history(self):
        from moot._prompts import challenger_prompt
        history = [Round(stage="blind", responses=(Response(model_id="a/m1", content="X"),))]
        result = challenger_prompt("Q?", history)
        assert "Q?" in result
        assert "X" in result
        assert "challenger" in result.lower()


class TestDefenderPrompt:
    def test_includes_objection(self):
        from moot._prompts import defender_prompt
        result = defender_prompt("Your argument is weak because...")
        assert "Your argument is weak because..." in result
        assert "concede" in result.lower()


class TestConvergePrompt:
    def test_includes_transcript(self):
        from moot._prompts import converge_prompt
        history = [Round(stage="blind", responses=(Response(model_id="a/m1", content="X"),))]
        result = converge_prompt("Q?", history)
        assert "Q?" in result
        assert "JSON" in result


class TestVotePrompt:
    def test_asks_for_short_answer(self):
        from moot._prompts import vote_prompt
        history = [Round(stage="blind", responses=(Response(model_id="a/m1", content="X"),))]
        result = vote_prompt("Q?", history)
        assert "Q?" in result


class TestParseVerdictJson:
    def test_valid_json(self):
        from moot._prompts import parse_verdict_json
        data = parse_verdict_json('{"decision": "Use X", "confidence": 0.85, "dissents": ["Y is better"]}')
        assert data["decision"] == "Use X"
        assert data["confidence"] == 0.85
        assert data["dissents"] == ["Y is better"]

    def test_json_in_markdown_code_block(self):
        from moot._prompts import parse_verdict_json
        text = '```json\n{"decision": "X", "confidence": 0.9, "dissents": []}\n```'
        data = parse_verdict_json(text)
        assert data["decision"] == "X"

    def test_missing_field_raises(self):
        import pytest
        from moot._prompts import parse_verdict_json
        with pytest.raises(ValueError, match="Missing"):
            parse_verdict_json('{"decision": "X"}')

    def test_invalid_json_raises(self):
        import pytest
        from moot._prompts import parse_verdict_json
        with pytest.raises(Exception):
            parse_verdict_json("not json at all")

    def test_empty_dissents(self):
        from moot._prompts import parse_verdict_json
        data = parse_verdict_json('{"decision": "X", "confidence": 1.0, "dissents": []}')
        assert data["dissents"] == []
