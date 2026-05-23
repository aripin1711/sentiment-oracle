"""Tests for NLP utilities."""

import math

import pytest

from src.utils.nlp_utils import (
    CRYPTO_BEARISH_TERMS,
    CRYPTO_BULLISH_TERMS,
    NEGATION_WORDS,
    STOPWORDS,
    calculate_readability_score,
    calculate_term_sentiment,
    calculate_text_sentiment,
    clean_text,
    detect_language_hints,
    detect_negation_context,
    extract_entities,
    extract_keywords,
    extract_sentences,
    preprocess_for_analysis,
    tokenize,
)


class TestCleanText:
    def test_remove_urls(self):
        text = "Check https://example.com for details"
        result = clean_text(text)
        assert "https" not in result
        assert "Check" in result

    def test_remove_html(self):
        text = "Hello <b>world</b> &amp; friends"
        result = clean_text(text)
        assert "<b>" not in result

    def test_remove_mentions(self):
        text = "Hey @user123 check this out"
        result = clean_text(text)
        assert "@user123" not in result

    def test_empty_text(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_preserve_punctuation(self):
        text = "Is this bullish? Yes!"
        result = clean_text(text)
        assert "?" in result or "!" in result


class TestTokenize:
    def test_basic_tokenization(self):
        tokens = tokenize("Hello World Test")
        assert tokens == ["hello", "world", "test"]

    def test_remove_stopwords(self):
        tokens = tokenize("This is a test of the system", remove_stopwords=True)
        assert "this" not in tokens
        assert "test" in tokens

    def test_empty_input(self):
        assert tokenize("") == []


class TestExtractSentences:
    def test_basic_extraction(self):
        sentences = extract_sentences("Hello world. This is a test. Another sentence here.")
        assert len(sentences) >= 2

    def test_empty_text(self):
        assert extract_sentences("") == []


class TestDetectNegationContext:
    def test_negation_detected(self):
        tokens = ["this", "is", "not", "bullish"]
        neg_map = detect_negation_context(tokens)
        # "bullish" at index 3 should be negated by "not" at index 2
        assert neg_map[3] is True

    def test_no_negation(self):
        tokens = ["this", "is", "bullish"]
        neg_map = detect_negation_context(tokens)
        assert neg_map[2] is False


class TestExtractKeywords:
    def test_basic_extraction(self):
        text = "bitcoin bitcoin bitcoin ethereum crypto blockchain"
        keywords = extract_keywords(text, top_n=5)
        assert len(keywords) > 0
        assert keywords[0][0] == "bitcoin"
        assert keywords[0][1] >= 3

    def test_empty_text(self):
        keywords = extract_keywords("")
        assert keywords == []


class TestCalculateTermSentiment:
    def test_bullish_text(self):
        tokens = ["moon", "bullish", "pump", "rally"]
        score = calculate_term_sentiment(tokens)
        assert score > 0

    def test_bearish_text(self):
        tokens = ["crash", "dump", "fear", "panic"]
        score = calculate_term_sentiment(tokens)
        assert score < 0

    def test_neutral_text(self):
        tokens = ["the", "weather", "is", "nice"]
        score = calculate_term_sentiment(tokens)
        assert score == 0.0

    def test_empty_tokens(self):
        assert calculate_term_sentiment([]) == 0.0

    def test_mixed_sentiment(self):
        tokens = ["bullish", "crash"]
        score = calculate_term_sentiment(tokens)
        assert -1.0 <= score <= 1.0

    def test_negated_bearish_is_mildly_bullish(self):
        tokens = ["not", "bearish"]
        score = calculate_term_sentiment(tokens)
        assert score >= 0


class TestCalculateTextSentiment:
    def test_bullish_text(self):
        score, conf = calculate_text_sentiment("Bitcoin is mooning! Bullish rally!")
        assert score > 0
        assert conf > 0

    def test_bearish_text(self):
        score, conf = calculate_text_sentiment("Market crash! Panic selling everywhere!")
        assert score < 0
        assert conf > 0

    def test_empty_text(self):
        score, conf = calculate_text_sentiment("")
        assert score == 0.0
        assert conf == 0.0

    def test_neutral_text(self):
        score, conf = calculate_text_sentiment("The weather is fine today.")
        assert -0.5 < score < 0.5


class TestExtractEntities:
    def test_detect_assets(self):
        text = "BTC and ETH are leading the market"
        entities = extract_entities(text)
        assert "BTC" in entities["assets"]
        assert "ETH" in entities["assets"]

    def test_detect_dollar_amounts(self):
        text = "Bitcoin hit $50,000 today"
        entities = extract_entities(text)
        assert any("$" in a for a in entities["amounts"])

    def test_detect_percentages(self):
        text = "BTC is up 5.2% today"
        entities = extract_entities(text)
        assert any("5.2%" in p for p in entities["percentages"])


class TestReadability:
    def test_readable_text(self):
        score = calculate_readability_score("This is a simple sentence. It is easy to read.")
        assert 0.0 <= score <= 1.0

    def test_empty_text(self):
        assert calculate_readability_score("") == 0.0


class TestLanguageHints:
    def test_english_text(self):
        assert detect_language_hints("Hello world this is English") == "en"

    def test_empty_text(self):
        assert detect_language_hints("") == "unknown"


class TestPreprocessForAnalysis:
    def test_full_pipeline(self):
        result = preprocess_for_analysis("Bitcoin is mooning! Bullish rally ahead!")
        assert "tokens" in result
        assert "sentiment_score" in result
        assert "sentiment_confidence" in result
        assert "keywords" in result
        assert "entities" in result
        assert "readability" in result
        assert result["token_count"] >= 0
