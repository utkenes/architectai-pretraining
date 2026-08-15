"""Deterministic text cleaning pipeline for continuous pretraining text."""

import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Literal

from architectai_pretraining.models import CorpusDocument

UnicodeForm = Literal["NFC", "NFD", "NFKC", "NFKD"]


class BaseCleaner(ABC):
    """Abstract base class for format-specific text cleaners."""

    @abstractmethod
    def clean_text(self, text: str) -> str:
        """Clean and normalize input text string."""
        pass

    def clean_document(self, doc: CorpusDocument) -> CorpusDocument:
        """Apply text cleaning to a CorpusDocument and return a new updated document."""
        cleaned_text = self.clean_text(doc.text)
        return doc.model_copy(update={"text": cleaned_text})


class TextCleaner(BaseCleaner):
    """Deterministic general-purpose text cleaner.

    Normalizes unicode, line endings, whitespace, and strips unprintable control characters
    without rewriting or altering domain concepts.
    """

    def __init__(
        self,
        unicode_form: UnicodeForm = "NFC",
        max_consecutive_newlines: int = 2,
        strip_control_chars: bool = True,
    ):
        self.unicode_form: UnicodeForm = unicode_form
        self.max_consecutive_newlines = max_consecutive_newlines
        self.strip_control_chars = strip_control_chars

    def clean_text(self, text: str) -> str:
        if not text:
            return ""

        # 1. Unicode normalization
        text = unicodedata.normalize(self.unicode_form, text)

        # 2. Line ending normalization (CRLF / CR -> LF)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Strip null and unwanted control characters (keep tab \t and newline \n)
        if self.strip_control_chars:
            text = "".join(
                ch for ch in text if ch == "\n" or ch == "\t" or (ord(ch) >= 32 and ord(ch) != 127)
            )

        # 4. Strip trailing spaces/tabs on each line
        lines = [line.rstrip(" \t") for line in text.split("\n")]
        text = "\n".join(lines)

        # 5. Normalize excessive blank lines (e.g. max 2 consecutive newlines)
        if self.max_consecutive_newlines > 0:
            pattern = r"\n{" + str(self.max_consecutive_newlines + 1) + r",}"
            replacement = "\n" * self.max_consecutive_newlines
            text = re.sub(pattern, replacement, text)

        # 6. Normalize trailing/leading document whitespace
        return text.strip()


class MarkdownCleaner(TextCleaner):
    """Specialized cleaner for Markdown documentation and ADRs.

    Inherits standard text cleaning and can apply Markdown-specific normalization rules.
    """

    def clean_text(self, text: str) -> str:
        cleaned = super().clean_text(text)
        # Additional markdown-specific cleanup (e.g. normalize bullet list markers if needed)
        return cleaned
