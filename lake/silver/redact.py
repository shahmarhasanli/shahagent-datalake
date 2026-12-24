"""Removes personal details from free text before it reaches silver.

Patterns find phones, emails, IBANs (checksum), cards (Luhn), AZ FIN codes, AZ passports, URLs with a
query string and IP addresses. The multilingual spaCy model ``xx_ent_wiki_sm`` (through Presidio)
and the rules in ``names.py`` find person names in EN, AZ, TR and RU text.

Each detail becomes a placeholder such as ``<PHONE_3f9a01c2>``. The suffix is a keyed hash of the
value and the conversation, so:
- the same value gets the same placeholder in every trace and message of one conversation, across runs
- the same value gets a different placeholder in another conversation, so silver can't link people
- without the key, nobody can tell which phone number a placeholder stands for

Gold renumbers the placeholders to ``<PHONE_1>``, ``<PHONE_2>``... per example.

Raise ``REDACTION_VERSION`` whenever a change here would redact differently, then rebuild silver.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    IbanRecognizer,
    IpRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
)

from lake.silver.names import AMBIGUOUS, find_names, fold, is_not_name, trim

REDACTION_VERSION = 2

LANGUAGE = "xx"  # spaCy's code for its multilingual model
NER_MODEL = "xx_ent_wiki_sm"

# Presidio entity -> our placeholder kind.
KINDS = {
    "PHONE_NUMBER": "PHONE",
    "EMAIL": "EMAIL",
    "IBAN_CODE": "IBAN",
    "CREDIT_CARD": "CARD",
    "AZ_FIN": "FIN",
    "AZ_PASSPORT": "PASSPORT",
    "URL_WITH_QUERY": "URL",
    "IP_ADDRESS": "IP",
    "PERSON": "PERSON",
}

PLACEHOLDER = re.compile(r"<(?:" + "|".join(sorted(set(KINDS.values()))) + r")_[0-9a-f]{8}>")

# Regions whose local phone formats we expect besides international "+..." numbers.
PHONE_REGIONS = ("AZ", "TR", "RU", "GE", "UA", "KZ", "AE", "GB", "DE", "US")

SCORE_THRESHOLD = 0.4

_UPPER = "A-ZÇƏĞIİÖŞÜ"
_LOWER = "a-zçəğıöşü"
_CAP = f"[{_UPPER}][{_LOWER}]+"
_CAP_STEM = f"[{_UPPER}][{_LOWER}]*"
_SURNAME_END = "(?:ova|yeva|eva|ov|yev|ev|zadə|zade|oğlu|qızı|lı|li|lu|lü|ovna|ovich)"


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    kind: str
    score: float


def _pattern(entity: str, regex: str, score: float, flags: int = re.MULTILINE) -> PatternRecognizer:
    return PatternRecognizer(
        supported_entity=entity,
        supported_language=LANGUAGE,
        patterns=[Pattern(entity.lower(), regex, score)],
        global_regex_flags=flags,
    )


def _build_analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": LANGUAGE, "model_name": NER_MODEL}],
            "ner_model_configuration": {
                "model_to_presidio_entity_mapping": {"PER": "PERSON"},
                "labels_to_ignore": ["LOC", "ORG", "MISC"],
                "low_confidence_score_multiplier": 1.0,
            },
        }
    )
    registry = RecognizerRegistry(supported_languages=[LANGUAGE])
    for recognizer in (
        PhoneRecognizer(supported_language=LANGUAGE, supported_regions=PHONE_REGIONS),
        IbanRecognizer(supported_language=LANGUAGE),
        CreditCardRecognizer(supported_language=LANGUAGE),
        IpRecognizer(supported_language=LANGUAGE),
        SpacyRecognizer(supported_language=LANGUAGE, supported_entities=["PERSON"]),
        # Presidio's own email recognizer looks TLDs up online; this one doesn't.
        _pattern("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", 1.0),
        _pattern("URL_WITH_QUERY", r"\bhttps?://[^\s?#<>\"]+\?[^\s#<>\"]+", 0.9),
        # AZ ID card number: AA + 7 digits; old passport: AZE + 8 digits.
        _pattern("AZ_PASSPORT", r"\b(?:AA\d{7}|AZE\d{8})\b", 0.8),
        # Azerbaijani-style full names: the model misses many. Capitalised first name(s), then a
        # surname with a typical ending (Həsənova, Əliyev, Quliyeva, Rzazadə, Hüseynoğlu, Hacılı).
        _pattern("PERSON", rf"\b{_CAP}(?:\s+{_CAP})?\s+{_CAP_STEM}{_SURNAME_END}\b", 0.7),
        # FIN: 7 upper-case letters/digits with at least two of each. Case-sensitive on purpose.
        _pattern("AZ_FIN", r"\b(?=(?:[A-Z]*\d){2})(?=(?:\d*[A-Z]){2})[0-9A-Z]{7}\b", 0.6),
    ):
        registry.add_recognizer(recognizer)
    return AnalyzerEngine(
        registry=registry,
        nlp_engine=provider.create_engine(),
        supported_languages=[LANGUAGE],
    )


class Redactor:
    """Not thread-safe. Create one per process: loading the name model takes a few seconds."""

    def __init__(self, key: bytes) -> None:
        if not key:
            raise ValueError("The redaction key is empty.")
        self._key = key
        self._analyzer = _build_analyzer()
        self._cached = lru_cache(maxsize=20_000)(self._redact)
        self._cached_names = lru_cache(maxsize=20_000)(self._names_in)

    def redact(self, text: str | None, scope: str, known_names: Iterable[str] = ()) -> str | None:
        """``text`` with every personal detail replaced. ``scope`` is the conversation (or run) id.

        ``known_names`` are names the caller already knows belong to a person (for example a chat
        message's author); they are replaced wherever they appear, even when the model misses them. So is each
        capitalised word of them: "Laura" when the author is "Laura Bennett".
        """
        if not text or not text.strip():
            return text
        names = tuple(sorted({name.strip() for name in known_names if name and len(name.strip()) >= 2}))
        return self._cached(text, scope, names)

    def names_in(self, text: str | None) -> frozenset[str]:
        """The person names in ``text``, to pass as ``known_names`` for the other messages of the conversation."""
        if not text or not text.strip():
            return frozenset()
        return self._cached_names(text)

    def _names_in(self, text: str) -> frozenset[str]:
        spans = _non_overlapping(self._find(text, ()))
        return frozenset(text[span.start : span.end] for span in spans if span.kind == "PERSON")

    def placeholder(self, kind: str, value: str, scope: str) -> str:
        normalized = _normalize(kind, value)
        digest = hmac.new(self._key, f"{scope}\x1f{kind}\x1f{normalized}".encode(), hashlib.sha256).hexdigest()
        return f"<{kind}_{digest[:8]}>"

    def _redact(self, text: str, scope: str, known_names: tuple[str, ...]) -> str:
        protected = [(match.start(), match.end()) for match in PLACEHOLDER.finditer(text)]
        spans = [span for span in self._find(text, known_names) if not _overlaps(span, protected)]

        result = text
        for span in sorted(_non_overlapping(spans), key=lambda item: item.start, reverse=True):
            value = text[span.start : span.end]
            result = result[: span.start] + self.placeholder(span.kind, value, scope) + result[span.end :]
        return result

    def _find(self, text: str, known_names: tuple[str, ...]) -> list[_Span]:
        spans: list[_Span] = []
        tagged: list[tuple[int, int]] = []  # by the name model
        for result in self._analyzer.analyze(text=text, language=LANGUAGE, score_threshold=SCORE_THRESHOLD):
            kind = KINDS.get(result.entity_type)
            if kind == "PERSON":
                tagged.append((result.start, result.end))
            elif kind is not None:
                spans.append(_Span(result.start, result.end, kind, result.score))
        names = find_names(text) + [name for start, end in tagged if (name := trim(text, start, end))]
        spans += [_Span(start, end, "PERSON", 0.85) for start, end in _merged(names)]

        for name in known_names:
            # "Mark" is a person, "mark the order as paid" is not.
            flags = 0 if fold(name) in AMBIGUOUS else re.IGNORECASE
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=flags):
                spans.append(_Span(match.start(), match.end(), "PERSON", 1.0))
            for word in name.split():
                if len(word) >= 3 and word[0].isupper() and not is_not_name(fold(word)) and fold(word) not in AMBIGUOUS:
                    for match in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", text):
                        spans.append(_Span(match.start(), match.end(), "PERSON", 0.8))
        return spans


def _normalize(kind: str, value: str) -> str:
    if kind in ("PHONE", "CARD"):
        digits = re.sub(r"\D", "", value)
        # +994 50 123 45 67 and 050 123 45 67 are the same AZ number.
        if kind == "PHONE" and digits.startswith("994"):
            digits = digits[3:]
        return digits.lstrip("0")
    if kind in ("IBAN", "FIN", "PASSPORT"):
        return re.sub(r"\s", "", value).upper()
    return " ".join(value.split()).casefold()


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Overlapping names as one, so a longer find is never cut to the shorter one."""
    result: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if result and start < result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def _overlaps(span: _Span, ranges: list[tuple[int, int]]) -> bool:
    return any(span.start < end and start < span.end for start, end in ranges)


def _non_overlapping(spans: list[_Span]) -> list[_Span]:
    """Keeps the strongest span where spans overlap: higher score first, then the longer one."""
    chosen: list[_Span] = []
    for span in sorted(spans, key=lambda item: (-item.score, -(item.end - item.start), item.start)):
        if not _overlaps(span, [(other.start, other.end) for other in chosen]):
            chosen.append(span)
    return chosen
