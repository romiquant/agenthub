"""Tokenization shared by the hash embedder, BM25 and the lexical reranker.

English / alphanumeric text is split into lowercase word tokens. CJK text has
no word boundaries, so each Han character is emitted as a unigram and every
pair of adjacent Han characters as a bigram; that gives both recall (unigram)
and phrase precision (bigram) without a segmentation dictionary or any
third-party dependency. Common English and Chinese stopwords are dropped so
they do not inflate similarity between unrelated texts.
"""

from __future__ import annotations

import re

_EN_STOPWORDS = frozenset(
    """
    a an the and or of to in on for with as at by from into about over under
    per via is are was were be been being am do does did done have has had
    can could should would will shall may might must i you he she it we they
    me him her us them my your his its our their this that these those what
    how when where who whom why which if then than so such not no yes
    """.split()
)

# Single-character function words. They also break a CJK run, so no bigram is
# formed across them (e.g. "公司的政策" -> 公司, 政策, not 司的 / 的政).
_ZH_STOP_CHARS = frozenset("的了是在和与及或对为以于之也都而被把让从吗呢吧啊这那有就")

_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def _is_han(char: str) -> bool:
    return bool(_HAN.match(char))


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Split ``text`` into lowercase word tokens plus CJK unigrams/bigrams."""
    tokens: list[str] = []
    word: list[str] = []
    prev_han: str | None = None

    def flush_word() -> None:
        if word:
            token = "".join(word).lower()
            word.clear()
            if not (remove_stopwords and token in _EN_STOPWORDS):
                tokens.append(token)

    for char in text:
        if _is_han(char):
            flush_word()
            if remove_stopwords and char in _ZH_STOP_CHARS:
                prev_han = None
                continue
            tokens.append(char)
            if prev_han is not None:
                tokens.append(prev_han + char)
            prev_han = char
        elif char.isalnum():
            prev_han = None
            word.append(char)
        else:
            prev_han = None
            flush_word()
    flush_word()
    return tokens
