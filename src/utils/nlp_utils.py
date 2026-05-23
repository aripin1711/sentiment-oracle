"""
Natural Language Processing utilities for sentiment analysis.

Provides text preprocessing, tokenization, keyword extraction,
and sentiment scoring using rule-based and statistical methods.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

# Crypto-specific sentiment lexicon
CRYPTO_BULLISH_TERMS: Set[str] = {
    "moon", "mooning", "bullish", "pump", "pumping", "breakout", "surge",
    "rally", "ath", "all-time-high", "all time high", "lambo", "hodl",
    "buy", "accumulate", "undervalued", "adoption", "partnership",
    "upgrade", "milestone", "growth", "profit", "gains", "soar",
    "rocket", "rocketing", "skyrocket", "dip", "buy the dip", "btfd",
    "bullrun", "bull run", "golden cross", "support", "recovery",
    "institutional", "approval", "etf", "halving", "deflationary",
    "milestone", "record", "mainstream", "utility", "innovation",
    "launch", "listing", "integration", "positive", "optimistic",
    "confidence", "strong", "stable", "resilient", "momentum",
    "outperform", "breakthrough", "success", "milestone",
}

CRYPTO_BEARISH_TERMS: Set[str] = {
    "bearish", "dump", "dumping", "crash", "crashing", "plunge",
    "sell", "selling", "liquidation", "liquidated", "rekt",
    "overvalued", "bubble", "scam", "rugpull", "rug pull", "hack",
    "hacked", "exploit", "vulnerability", "fear", "panic",
    "capitulation", "death cross", "resistance", "correction",
    "decline", "drop", "fall", "tumble", "plummet", "collapse",
    "ban", "regulation", "sec", "lawsuit", "fraud", "ponzi",
    "fud", "uncertainty", "doubt", "warning", "risk", "volatile",
    "volatility", "outflow", "weak", "struggle", "concern",
    "negative", "pessimistic", "cautious", "worried", "bear",
}

INTENSIFIERS: Dict[str, float] = {
    "very": 1.5,
    "extremely": 2.0,
    "incredibly": 2.0,
    "massive": 1.8,
    "huge": 1.7,
    "insane": 1.8,
    "absolutely": 1.6,
    "completely": 1.5,
    "totally": 1.4,
    "super": 1.5,
    "really": 1.3,
    "highly": 1.4,
    "deeply": 1.3,
    "slightly": 0.5,
    "somewhat": 0.7,
    "slightly": 0.5,
    "a bit": 0.6,
    "a little": 0.6,
}

NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nobody", "nothing",
    "nowhere", "nor", "cannot", "can't", "won't", "don't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't",
    "couldn't", "mightn't", "mustn't",
}

# Stopwords for text processing
STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "can", "this", "that", "these", "those", "it", "its", "i", "me",
    "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "they", "them", "their", "what", "which", "who", "whom",
    "when", "where", "why", "how", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "than", "too",
    "very", "just", "about", "above", "after", "again", "also",
    "any", "because", "before", "below", "between", "both",
    "but", "by", "during", "each", "for", "from", "further",
    "get", "got", "here", "if", "into", "more", "no", "not",
    "only", "or", "own", "same", "so", "still", "then", "there",
    "through", "under", "until", "up", "while", "out", "over",
}


def clean_text(text: str) -> str:
    """Clean and normalize text for analysis."""
    if not text:
        return ""
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove mentions
    text = re.sub(r'@\w+', '', text)
    # Remove hashtag symbols but keep the text
    text = re.sub(r'#(\w+)', r'\1', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove special characters but keep punctuation for sentence analysis
    text = re.sub(r'[^\w\s!?.,;:\'-]', '', text)
    return text


def tokenize(text: str, remove_stopwords: bool = False) -> List[str]:
    """Tokenize text into lowercase words."""
    text = clean_text(text).lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def extract_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    text = clean_text(text)
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]


def detect_negation_context(tokens: List[str], window: int = 3) -> Dict[int, bool]:
    """Detect negation context around each token position."""
    negation_map: Dict[int, bool] = {}
    for i, token in enumerate(tokens):
        is_negated = False
        start = max(0, i - window)
        for j in range(start, i):
            if tokens[j] in NEGATION_WORDS:
                is_negated = True
                break
            # Negation scope ends at punctuation-like words
            if tokens[j] in ("but", "however", "although", "yet"):
                is_negated = False
        negation_map[i] = is_negated
    return negation_map


def extract_keywords(text: str, top_n: int = 10) -> List[Tuple[str, int]]:
    """Extract top keywords from text based on frequency."""
    tokens = tokenize(text, remove_stopwords=True)
    # Also extract bigrams
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    all_terms = tokens + bigrams
    counter = Counter(all_terms)
    return counter.most_common(top_n)


def calculate_term_sentiment(
    tokens: List[str],
    bullish_terms: Optional[Set[str]] = None,
    bearish_terms: Optional[Set[str]] = None,
) -> float:
    """Calculate sentiment score based on crypto-specific term matching."""
    if bullish_terms is None:
        bullish_terms = CRYPTO_BULLISH_TERMS
    if bearish_terms is None:
        bearish_terms = CRYPTO_BEARISH_TERMS

    if not tokens:
        return 0.0

    negation_map = detect_negation_context(tokens)
    bullish_score = 0.0
    bearish_score = 0.0

    for i, token in enumerate(tokens):
        multiplier = 1.0
        # Check for preceding intensifiers
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            multiplier = INTENSIFIERS[tokens[i - 1]]

        is_negated = negation_map.get(i, False)

        if token in bullish_terms:
            if is_negated:
                bearish_score += 1.0 * multiplier
            else:
                bullish_score += 1.0 * multiplier
        elif token in bearish_terms:
            if is_negated:
                bullish_score += 0.5 * multiplier  # Negated bearish is mildly bullish
            else:
                bearish_score += 1.0 * multiplier

    # Also check multi-word phrases
    text_joined = " ".join(tokens)
    for phrase in bullish_terms:
        if " " in phrase and phrase in text_joined:
            bullish_score += 1.5
    for phrase in bearish_terms:
        if " " in phrase and phrase in text_joined:
            bearish_score += 1.5

    total = bullish_score + bearish_score
    if total == 0:
        return 0.0

    # Normalize to [-1, 1]
    raw_score = (bullish_score - bearish_score) / total
    # Apply sigmoid-like compression for more moderate scores
    return math.tanh(raw_score)


def calculate_text_sentiment(text: str) -> Tuple[float, float]:
    """
    Calculate sentiment score and confidence for a text.

    Returns:
        Tuple of (score, confidence) where score is in [-1, 1]
        and confidence is in [0, 1].
    """
    if not text or not text.strip():
        return 0.0, 0.0

    tokens = tokenize(text, remove_stopwords=True)
    if not tokens:
        return 0.0, 0.0

    # Term-based sentiment
    term_score = calculate_term_sentiment(tokens)

    # Punctuation analysis
    exclamation_count = text.count("!")
    question_count = text.count("?")
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

    # Intensity modifier based on punctuation/caps
    intensity = 1.0
    if exclamation_count >= 3:
        intensity *= 1.3
    if caps_ratio > 0.5 and len(text) > 10:
        intensity *= 1.2
    if question_count >= 2:
        intensity *= 0.9  # Questions are less certain

    # Apply intensity
    adjusted_score = math.tanh(term_score * intensity)

    # Confidence calculation
    # More crypto-specific terms = higher confidence
    crypto_term_count = sum(
        1 for t in tokens
        if t in CRYPTO_BULLISH_TERMS or t in CRYPTO_BEARISH_TERMS
    )
    term_coverage = crypto_term_count / max(len(tokens), 1)
    length_factor = min(1.0, len(tokens) / 20)  # More text = more confidence
    confidence = min(1.0, 0.3 + term_coverage * 2.0 + length_factor * 0.3)

    return adjusted_score, confidence


def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract cryptocurrency and project entities from text."""
    # Common crypto asset patterns
    asset_pattern = r'\b(BTC|ETH|SOL|ADA|DOT|MATIC|AVAX|LINK|XRP|DOGE|'
    asset_pattern += r'SHIB|UNI|AAVE|MKR|COMP|SNX|YFI|CRV|LTC|BCH|'
    asset_pattern += r'BNB|FTX|ATOM|NEAR|FTM|ALGO|ICP|FIL|APE|OP|ARB)\b'

    # Dollar amounts
    dollar_pattern = r'\$[\d,.]+[KMBTkmbt]?'

    # Percentage patterns
    pct_pattern = r'[+-]?\d+\.?\d*%'

    assets = re.findall(asset_pattern, text, re.IGNORECASE)
    amounts = re.findall(dollar_pattern, text)
    percentages = re.findall(pct_pattern, text)

    return {
        "assets": list(set(a.upper() for a in assets)),
        "amounts": amounts,
        "percentages": percentages,
    }


def calculate_readability_score(text: str) -> float:
    """Calculate a simple readability score (0-1, higher = easier to read)."""
    if not text:
        return 0.0
    sentences = extract_sentences(text)
    words = tokenize(text)
    if not sentences or not words:
        return 0.0

    avg_sentence_length = len(words) / len(sentences)
    avg_word_length = sum(len(w) for w in words) / len(words)

    # Simple readability metric
    score = 1.0 - (avg_sentence_length / 50.0 + avg_word_length / 15.0) / 2.0
    return max(0.0, min(1.0, score))


def detect_language_hints(text: str) -> str:
    """Simple language detection based on character patterns."""
    if not text:
        return "unknown"
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio > 0.9:
        return "en"
    elif ascii_ratio > 0.7:
        return "mixed"
    else:
        return "non-english"


def preprocess_for_analysis(text: str) -> Dict[str, Any]:
    """Full preprocessing pipeline returning all useful features."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned, remove_stopwords=True)
    all_tokens = tokenize(cleaned, remove_stopwords=False)
    sentences = extract_sentences(cleaned)
    keywords = extract_keywords(cleaned, top_n=10)
    entities = extract_entities(cleaned)
    score, confidence = calculate_text_sentiment(cleaned)
    readability = calculate_readability_score(cleaned)

    return {
        "cleaned_text": cleaned,
        "tokens": tokens,
        "all_tokens": all_tokens,
        "sentences": sentences,
        "keywords": keywords,
        "entities": entities,
        "sentiment_score": score,
        "sentiment_confidence": confidence,
        "readability": readability,
        "token_count": len(tokens),
        "sentence_count": len(sentences),
    }
