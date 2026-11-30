"""Web-facing search engine for Part 4.

This module does NOT re-implement ranking. It wraps the Part 3 class
`Part3Ranker` (project_progress/part_3/part3_ranking.py), which itself builds on
the Part 2 inverted index and the Part 1 preprocessing. Part 4 only adds what a
web application needs:

* load everything ONCE at server start-up (index, IDF, norms), not per request;
* one general `search(query, ...)` function the Flask routes can call;
* a registry of ranking methods so the UI can offer a dropdown;
* lazy Word2Vec training (only the first time someone selects it), because
  training takes time and most users never pick it;
* results returned as `ResultItem` objects with every field the results page needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from myapp.search.load_corpus import build_corpus
from myapp.search.objects import Document, ResultItem
from project_progress.part_3.part3_ranking import Part3Ranker

# Ranking methods offered in the UI: key used in URLs -> (label shown to the user, Part3Ranker method name)
RANKING_METHODS: Dict[str, tuple[str, str]] = {
    "custom_adjusted": ("Smart Shopper (adjusted)", "custom_adjusted"),
    "custom": ("Smart Shopper", "custom"),
    "bm25": ("BM25", "bm25"),
    "tfidf": ("TF-IDF + cosine", "tfidf_cosine"),
    "word2vec": ("Word2Vec + cosine", "word2vec_cosine"),
}
DEFAULT_METHOD = "custom_adjusted"

# product_details keys shown next to each result. Titles in this dataset are very
# generic (only ~5,950 distinct titles for 28,080 products), so these attributes are
# what lets a user tell "Solid Men Brown Track Pants" #1 from #2.
KEY_ATTRIBUTES = ("Color", "Fabric", "Pattern", "Fit", "Type", "Sleeve")


def _fingerprint(doc: Document) -> tuple:
    """Identity of a listing for duplicate detection: two rows are 'the same
    listing' only if every user-visible field is identical (about 820 rows of the
    corpus). Products that merely share a title are NOT merged."""
    return (doc.title, doc.description, doc.brand, doc.seller, doc.selling_price,
            tuple(sorted((doc.product_details or {}).items())))


def key_attributes(doc: Document, limit: int = 4) -> Dict[str, str]:
    """Pick up to `limit` distinguishing attributes from product_details."""
    details = doc.product_details or {}
    picked = [(k, str(details[k])) for k in KEY_ATTRIBUTES if details.get(k)]
    return dict(picked[:limit])


@dataclass
class SearchResponse:
    """Everything one search produces. `total_found` is the size of the full AND
    candidate set; `results` is only the top-k page that is displayed."""
    query: str
    method: str
    results: List[ResultItem] = field(default_factory=list)
    total_found: int = 0          # all AND matches, before removing exact copies
    duplicates_hidden: int = 0    # exact copies skipped while filling the top-k page
    price_filtered: int = 0       # matches removed by the price constraint
    cheapest_excluded: Optional[float] = None  # lowest price among those removed (for messages)
    elapsed_ms: float = 0.0


class SearchEngine:
    """Loads the Part 3 ranker once and exposes a single `search` function."""

    def __init__(self, repo_root: Path):
        start = time.perf_counter()
        # from_repo() unzips data/processed_data.zip on first run if needed
        self.ranker = Part3Ranker.from_repo(Path(repo_root))
        self.corpus: Dict[str, Document] = build_corpus(self.ranker.products)
        self._w2v_ready = False
        print(f"Search engine ready: {len(self.corpus)} products "
              f"in {time.perf_counter() - start:.1f}s")

    def _ensure_word2vec(self) -> None:
        """Train Word2Vec on first use only (same parameters as Part 3)."""
        if not self._w2v_ready:
            print("Training Word2Vec for the first time...")
            self.ranker.train_word2vec()
            self._w2v_ready = True

    def search(self, query: str, method: str = DEFAULT_METHOD, top_k: int = 20,
               min_price: Optional[float] = None, max_price: Optional[float] = None) -> SearchResponse:
        """General search function called by the web app.

        :param query: free-text query typed by the user (price words already removed,
                      see myapp/search/query_parser.py)
        :param method: key of RANKING_METHODS (unknown keys fall back to the default)
        :param top_k: how many ranked documents to return for display
        :param min_price, max_price: optional filter on selling_price, applied after
                      ranking so the order of the remaining products is unchanged
        :return: SearchResponse with ranked ResultItems (rank 1 = best)
        """
        query = (query or "").strip()
        if method not in RANKING_METHODS:
            method = DEFAULT_METHOD
        response = SearchResponse(query=query, method=method)
        if not query:
            return response

        start = time.perf_counter()
        if method == "word2vec":
            self._ensure_word2vec()
        rank_fn: Callable = getattr(self.ranker, RANKING_METHODS[method][1])
        ranked = rank_fn(query)  # list of (pid, score), already sorted best-first

        if min_price is not None or max_price is not None:
            def in_budget(pid):
                price = self.corpus[pid].selling_price
                return price is not None and (min_price is None or price >= min_price) \
                    and (max_price is None or price <= max_price)
            kept_ranked = [(pid, sc) for pid, sc in ranked if in_budget(pid)]
            response.price_filtered = len(ranked) - len(kept_ranked)
            removed = [self.corpus[pid].selling_price for pid, _ in ranked
                       if not in_budget(pid) and self.corpus[pid].selling_price is not None]
            response.cheapest_excluded = min(removed) if removed else None
            ranked = kept_ranked
        response.total_found = len(ranked)
        # Walk the ranking best-first, keep the first (best-ranked) copy of each
        # listing, and attach later identical copies to it instead of showing them.
        kept: Dict[tuple, ResultItem] = {}
        for pid, score in ranked:
            doc = self.corpus[pid]
            fp = _fingerprint(doc)
            if fp in kept:
                kept[fp].identical_listings += 1
                response.duplicates_hidden += 1
                continue
            if len(response.results) == top_k:
                continue  # page is full; keep scanning only to count copies of shown items
            item = ResultItem(
                pid=pid, rank=len(response.results) + 1, score=round(float(score), 4),
                title=doc.title, description=doc.description, brand=doc.brand,
                category=doc.category, sub_category=doc.sub_category,
                selling_price=doc.selling_price, actual_price=doc.actual_price,
                discount=doc.discount, average_rating=doc.average_rating,
                out_of_stock=doc.out_of_stock, url=doc.url,
                key_attributes=key_attributes(doc),
            )
            kept[fp] = item
            response.results.append(item)
        response.elapsed_ms = (time.perf_counter() - start) * 1000
        return response
