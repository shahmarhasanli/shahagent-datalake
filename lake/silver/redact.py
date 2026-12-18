"""Removes personal details from free text before it reaches silver.

Patterns find phones, emails, IBANs (checksum), cards (Luhn), AZ FIN codes, AZ passports, URLs with a
query string and IP addresses. The multilingual spaCy model ``xx_ent_wiki_sm`` (through Presidio)
finds person names in EN, AZ, TR and RU text.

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

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    IbanRecognizer,
    IpRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
)

REDACTION_VERSION = 1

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

# Words the name model tags as part of a name but aren't: greetings, honorifics, "my name is".
# Lower case. Trimmed from either end of a PERSON span.
NOT_NAME_WORDS = frozenset(
    {
        # az
        "salam", "sağ", "sağol", "hörmətli", "əziz", "adım", "mənim", "mən", "xanım", "bəy", "müəllim",
        "həkim", "doktor", "təşəkkür", "xahiş", "sabahınız", "axşamınız", "xeyir",
        # tr
        "merhaba", "selam", "sayın", "değerli", "benim", "ben", "hanım", "bey", "hocam", "teşekkürler",
        "günaydın", "iyi",
        # ru
        "здравствуйте", "привет", "уважаемый", "уважаемая", "меня", "зовут",
        # en
        "hi", "hello", "hey", "dear", "thanks", "mr", "mrs", "ms", "dr", "my", "name", "is", "i", "am",
        # ordinary words the model tags before numbers and links
        "card", "kart", "iban", "email", "e-mail", "phone", "telefon", "telefonum", "nömrə", "nömrəm", "link",
        "customer", "müştəri", "client",
        # places the model tags as people
        "bakı", "baku", "gəncə", "sumqayıt", "şəki", "lənkəran", "quba", "mingəçevir", "naxçıvan", "şirvan",
        "azərbaycan", "azerbaijan", "istanbul", "i̇stanbul", "ankara", "izmir", "i̇zmir", "türkiyə", "türkiye",
        "moskva", "tbilisi", "dubai", "london",
        # capitalised at the start of a sentence
        "sabah", "bu", "bugün", "yarın", "today", "tomorrow",
    }
)  # fmt: skip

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

    def redact(self, text: str | None, scope: str, known_names: Iterable[str] = ()) -> str | None:
        """``text`` with every personal detail replaced. ``scope`` is the conversation (or run) id.

        ``known_names`` are names the caller already knows belong to a person (for example a chat
        message's author); they are replaced wherever they appear, even when the model misses them.
        """
        if not text or not text.strip():
            return text
        names = tuple(sorted({name.strip() for name in known_names if name and len(name.strip()) >= 2}))
        return self._cached(text, scope, names)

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
        results: list[RecognizerResult] = self._analyzer.analyze(
            text=text, language=LANGUAGE, score_threshold=SCORE_THRESHOLD
        )
        for result in results:
            kind = KINDS.get(result.entity_type)
            if kind is None:
                continue
            start, end = result.start, result.end
            if kind == "PERSON":
                trimmed = _trim_name(text, start, end)
                if trimmed is None:
                    continue
                start, end = trimmed
            spans.append(_Span(start, end, kind, result.score))

        for name in known_names:
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=re.IGNORECASE):
                spans.append(_Span(match.start(), match.end(), "PERSON", 1.0))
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


_WORD = re.compile(r"\w+", re.UNICODE)


def _trim_name(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The span without greeting/honorific words at either end; None when nothing name-like is left."""
    words = [(m.start() + start, m.end() + start, m.group()) for m in _WORD.finditer(text[start:end])]
    while words and words[0][2].casefold() in NOT_NAME_WORDS:
        words.pop(0)
    # A name ends at the first lower-case word ("Sabah gəlin" is not a name).
    for index, word in enumerate(words):
        if not word[2][:1].isupper():
            words = words[:index]
            break
    while words and words[-1][2].casefold() in NOT_NAME_WORDS:
        words.pop()
    if not words:
        return None
    # A real name starts with a capital letter; the model also tags capitalised ordinary words.
    if not words[0][2][:1].isupper() or len(words[0][2]) < 2:
        return None
    return words[0][0], words[-1][1]


def _overlaps(span: _Span, ranges: list[tuple[int, int]]) -> bool:
    return any(span.start < end and start < span.end for start, end in ranges)


def _non_overlapping(spans: list[_Span]) -> list[_Span]:
    """Keeps the strongest span where spans overlap: higher score first, then the longer one."""
    chosen: list[_Span] = []
    for span in sorted(spans, key=lambda item: (-item.score, -(item.end - item.start), item.start)):
        if not _overlaps(span, [(other.start, other.end) for other in chosen]):
            chosen.append(span)
    return chosen
