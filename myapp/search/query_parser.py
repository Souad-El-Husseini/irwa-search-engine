"""Query understanding for the web search: price constraints, filler words and
gender words.

Shoppers often type a budget into the query ("silk dress under 500"). Our Part 2
retrieval is conjunctive (AND), so the words "under" and "500" would have to appear
in the product text and the search would usually return nothing. We therefore take
the price constraint out of the text, search with the remaining words, and apply the
constraint as a filter on selling_price.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_NUM = r"(?:rs\.?|inr|₹)?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:rs\.?|inr|rupees?|₹)?"
# "between 500 and 1000", "500-1000", "500 to 1000"
_RANGE = re.compile(r"\b(?:between\s+)?" + _NUM + r"\s*(?:-|to|and)\s*" + _NUM + r"(?=\s|$)", re.I)
_MAX = re.compile(r"\b(?:under|below|less\s+than|cheaper\s+than|max(?:imum)?|up\s+to|upto|within)\s+" + _NUM, re.I)
_MIN = re.compile(r"\b(?:over|above|more\s+than|min(?:imum)?|from|at\s+least)\s+" + _NUM, re.I)
_MAX_SYMBOL = re.compile(r"<\s*=?\s*" + _NUM)
_MIN_SYMBOL = re.compile(r">\s*=?\s*" + _NUM)
# Conversational openings that are instructions, not product words ("show me a ...").
# With AND retrieval, leaving them in would make the search return nothing.
_FILLER = re.compile(r"^\s*(?:please\s+)?(?:can you\s+)?(?:search(?:\s+for)?|find(?:\s+me)?|show(?:\s+me)?|"
                     r"get(?:\s+me)?|look(?:ing)?\s+for|i\s+(?:want|need|am\s+looking\s+for|'m\s+looking\s+for)|"
                     r"give\s+me|recommend(?:\s+me)?)\b\s*(?:(?:some|a|an|the)\b\s*)?", re.I)

# Gender words: the dataset's titles always say "Men"/"Women" (about 13,000 titles each)
# and never "man"/"woman", and Porter stemming does not merge these irregular plurals.
# So "man brown pant" found nothing. We rewrite the user's word to the catalogue's word.
_GENDER = [
    (re.compile(r"\b(?:man|male|males|mens|men's|gents?|gentlemen|gentleman)\b", re.I), "men"),
    (re.compile(r"\b(?:woman|female|females|womens|women's|ladies|lady|lady's)\b", re.I), "women"),
]


@dataclass
class ParsedQuery:
    text: str                       # query used for retrieval (constraint removed)
    original: str                   # what the user typed
    min_price: Optional[float] = None
    max_price: Optional[float] = None

    @property
    def has_price(self) -> bool:
        return self.min_price is not None or self.max_price is not None

    def describe(self) -> str:
        if self.min_price is not None and self.max_price is not None:
            return f"between ₹{self.min_price:,.0f} and ₹{self.max_price:,.0f}"
        if self.max_price is not None:
            return f"up to ₹{self.max_price:,.0f}"
        if self.min_price is not None:
            return f"from ₹{self.min_price:,.0f}"
        return ""


def _value(s: str) -> float:
    return float(s.replace(",", ""))


def parse_query(query: str) -> ParsedQuery:
    """Extract a price range from the query and return the cleaned retrieval text."""
    text = query or ""
    parsed = ParsedQuery(text=text.strip(), original=text.strip())
    text = _FILLER.sub("", text)

    m = _RANGE.search(text)
    if m:
        lo, hi = sorted((_value(m.group(1)), _value(m.group(2))))
        # only treat it as a price if it looks like one (avoid sizes like "28-30")
        if hi >= 100:
            parsed.min_price, parsed.max_price = lo, hi
            text = text[:m.start()] + " " + text[m.end():]
    for pattern, attr in ((_MAX, "max_price"), (_MAX_SYMBOL, "max_price"),
                          (_MIN, "min_price"), (_MIN_SYMBOL, "min_price")):
        m = pattern.search(text)
        if m and getattr(parsed, attr) is None:
            setattr(parsed, attr, _value(m.group(1)))
            text = text[:m.start()] + " " + text[m.end():]

    text = re.sub(r"\b(?:price|priced|costing|cost|budget|rs\.?|inr|rupees?)\b|₹", " ", text, flags=re.I) \
        if parsed.has_price else text
    for pattern, word in _GENDER:
        text = pattern.sub(word, text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)          # no space before punctuation
    parsed.text = re.sub(r"\s+", " ", text).strip(" .,;:!?")  # no trailing "." left by "under 1000."
    return parsed
