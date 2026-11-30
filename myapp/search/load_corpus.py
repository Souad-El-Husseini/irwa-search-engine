"""Build the web app's document corpus from the Part 1/2 processed data.

The web app does not read the raw course JSON. It reuses the exact product
table that Part3Ranker already loaded (data/fashion_products.csv), so the
documents shown on the results/details pages are always the same rows that
were ranked. This avoids loading the 28k products twice at start-up.
"""
from __future__ import annotations

import ast
import math
from typing import Any, Dict

import pandas as pd

from myapp.search.objects import Document


def _clean(value: Any) -> Any:
    """Turn pandas NaN into None so the pydantic model gets real 'missing' values."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _parse_details(value: Any) -> Any:
    """product_details is stored in the CSV as the string of a list of one-key dicts,
    e.g. "[{'Fabric': 'Cotton'}, {'Color': 'Blue'}]". Parse it back to a list;
    Document's validator then merges it into a single {attribute: value} dict."""
    if isinstance(value, str) and value.startswith("["):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    return None


def build_corpus(products: pd.DataFrame) -> Dict[str, Document]:
    """Convert the products DataFrame into {pid: Document}.

    :param products: the DataFrame held by Part3Ranker (one row per product)
    :return: dictionary keyed by product id, used for result and detail pages
    """
    corpus: Dict[str, Document] = {}
    for row in products.to_dict("records"):
        row = {key: _clean(val) for key, val in row.items()}
        row["pid"] = str(row["pid"])
        row["title"] = row.get("title") or "(untitled product)"
        row["product_details"] = _parse_details(row.get("product_details"))
        row["out_of_stock"] = bool(row.get("out_of_stock") or False)
        corpus[row["pid"]] = Document(**row)
    return corpus
