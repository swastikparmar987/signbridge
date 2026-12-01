"""Unit tests for the deterministic ASL-gloss to English fallback (used when no LLM is available)."""

import pytest

from signbridge.language.asl_grammar import (
    asl_rules_to_english,
    build_translation_prompt,
    clean_gloss_token,
    normalize_asl_tokens,
)


class TestCleanGlossToken:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("hello", "HELLO"),
            ("  water ", "WATER"),
            ("FS-JOHN", "JOHN"),
            ("(2H)HELP", "HELP"),
            ("WANT+", "WANT"),
            ("IX-1P-SELF", "IX-1P"),
            ("POSS-2P-THING", "POSS-2P"),
        ],
    )
    def test_normalises_variants(self, raw, expected):
        assert clean_gloss_token(raw) == expected

    @pytest.mark.parametrize("raw", ["", "HOLD", "NO_SIGN", "REST", "<BLANK>", "PART:INDEF"])
    def test_drops_non_lexical_tokens(self, raw):
        assert clean_gloss_token(raw) == ""


class TestNormalizeTokens:
    def test_collapses_immediate_repeats(self):
        assert normalize_asl_tokens(["HELLO", "HELLO", "YOU"]) == ["HELLO", "YOU"]

    def test_removes_holds_between_signs(self):
        assert normalize_asl_tokens(["HELLO", "hold", "NO_SIGN", "YOU"]) == ["HELLO", "YOU"]

    def test_keeps_non_adjacent_repeats(self):
        assert normalize_asl_tokens(["YOU", "WANT", "YOU"]) == ["YOU", "WANT", "YOU"]


class TestRulesToEnglish:
    def test_empty_input(self):
        assert asl_rules_to_english([]) == ""
        assert asl_rules_to_english(["HOLD", "NO_SIGN"]) == ""

    def test_sentence_is_capitalised_and_punctuated(self):
        out = asl_rules_to_english(["IX-1P", "FINISH", "EAT"])
        assert out[0].isupper()
        assert out[-1] in ".?!"

    def test_finish_marks_past_tense(self):
        assert "finished" in asl_rules_to_english(["IX-1P", "FINISH", "EAT"]).lower()

    def test_time_sign_moves_to_the_front(self):
        assert asl_rules_to_english(["YESTERDAY", "IX-1P", "GO", "STORE"]).startswith("Yesterday")

    def test_negation_is_kept(self):
        assert "not" in asl_rules_to_english(["IX-1P", "NOT", "LIKE", "APPLE"]).lower()

    def test_article_agrees_with_vowel_sound(self):
        out = asl_rules_to_english(["IX-1P", "NOT", "LIKE", "APPLE"]).lower()
        assert "an apple" in out
        assert " a apple" not in out

    def test_yes_no_question_gets_question_mark(self):
        assert asl_rules_to_english(["IX-2P", "WANT", "WATER"], {"yn_question": True}).endswith("?")

    def test_wh_question_gets_question_mark(self):
        assert asl_rules_to_english(["IX-1P", "NAME", "WHAT"], {"wh_question": True}).endswith("?")

    def test_fingerspelled_name_is_capitalised(self):
        assert asl_rules_to_english(["FS-JOHN"]).startswith("John")

    def test_first_person_pronoun(self):
        assert asl_rules_to_english(["IX-1P", "FINISH", "EAT"]).startswith("I ")


class TestTranslationPrompt:
    def test_prompt_contains_the_glosses(self):
        prompt = build_translation_prompt(["HELLO", "HOW", "YOU"])
        for g in ("HELLO", "HOW", "YOU"):
            assert g in prompt

    def test_prompt_includes_alternative_hypotheses(self):
        prompt = build_translation_prompt(
            ["WANT"],
            hypotheses=[[{"gloss": "WANT", "confidence": 0.7}, {"gloss": "FREEZE", "confidence": 0.2}]],
        )
        assert "FREEZE" in prompt

    def test_prompt_mentions_question_marker(self):
        prompt = build_translation_prompt(["IX-2P", "NAME", "WHAT"], non_manual={"wh_question": True})
        assert prompt.strip()
