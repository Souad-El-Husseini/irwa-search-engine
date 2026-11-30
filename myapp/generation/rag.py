"""RAG: an LLM summary of the search results (Groq API).

Two versions are kept so they can be compared (see /rag_compare and the report):

* BASELINE - the pipeline given with the course template, unchanged: the LLM sees only
  the PID and title of the top 20 results and decides everything else itself.

* IMPROVED - our version, with three improvements:
  1. Rich, compact context: the top 8 results with brand, price, discount, rating,
     stock and key attributes, plus an overview of the whole result set computed in
     Python (so those numbers can never be hallucinated).
  2. Decisions made before the LLM: no results, everything over budget, or no API key
     are answered directly in code, without an LLM call (faster, and always correct).
     Price limits in the query ("under 500") are parsed and applied as a filter.
  3. Grounding check after the LLM: every product the answer recommends must be one
     of the products it was given; otherwise the answer is replaced by a safe fallback.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env

NO_MATCH = "None of the retrieved products fits the request."
PID_RE = re.compile(r"\b[A-Z0-9]{16}\b")   # product ids in this dataset are 16 upper-case characters


@dataclass
class RagAnswer:
    """What the results page shows. `products` = recommended results, as ResultItems."""
    text: str
    mode: str                      # "baseline" or "improved"
    used_llm: bool = False
    latency_ms: float = 0.0
    products: list = field(default_factory=list)
    note: Optional[str] = None     # short explanation shown under the answer (e.g. a fallback)
    prompt: str = ""               # kept for the comparison page

    def __str__(self):
        return self.text


class RAGGenerator:

    # ------------------------------------------------------------------ baseline (course template)
    BASELINE_PROMPT = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    # ------------------------------------------------------------------ improved
    SYSTEM_PROMPT = f"""You are the shopping assistant of a fashion e-commerce search engine.
You receive the user's request and the top products found by the search engine.
Rules:
- Use ONLY the facts written in the product list. Never invent sizes, materials, reviews or prices.
- A product fits only if its type matches what the user asks for (e.g. a dress for "dress") and it
  respects every colour, material, gender or budget the user states.
- Among fitting products, prefer in-stock items, then higher rating, then better price/discount.
  Ignore the scores' order if a lower-ranked product clearly fits better.
- Recommend one best product and at most one alternative. Refer to each by its label and PID.
- If no product fits, answer exactly: "{NO_MATCH}" and then one sentence saying what is missing.
- Plain text, at most 110 words, in this format:
Best pick: [P#] <title> (<brand>) - PID <pid>
Why: <one or two sentences citing price, rating, stock or attributes from the list>
Alternative: [P#] <title> - PID <pid> - <the trade-off in a few words>"""

    USER_PROMPT = """User request: {query}
{constraint}
Overview (computed by the search engine): {overview}

Top products, in ranked order:
{products}"""

    def __init__(self, mode: Optional[str] = None, top_n: int = 8):
        self.mode = (mode or os.getenv("RAG_MODE", "improved")).lower()
        self.top_n = top_n
        self._client = None
        self.truncated = False

    # ------------------------------------------------------------------ LLM access
    def _llm(self, messages: list) -> str:
        """Call Groq once. Raises if the key is missing or the call fails."""
        if self._client is None:
            from groq import Groq
            # timeout + 1 retry: a slow API must not block the results page for a minute
            self._client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=20, max_retries=1)
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        extra = {}
        if "gpt-oss" in model:
            # reasoning models spend tokens "thinking" before answering; keep it short
            extra["reasoning_effort"] = "low"
        completion = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,      # low: factual, repeatable answers
            # budget for the answer (+ the model's reasoning, for reasoning models);
            # the prompt itself limits the visible answer to ~110 words
            max_tokens=2048,
            **extra,
        )
        text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"empty answer from {model} "
                               f"(finish_reason={completion.choices[0].finish_reason})")
        if completion.choices[0].finish_reason == "length":
            text += " …"
            self.truncated = True   # read by the caller to add a note
        return text

    @staticmethod
    def has_key() -> bool:
        return bool(os.getenv("GROQ_API_KEY"))

    # ------------------------------------------------------------------ public entry point
    def generate_response(self, user_query: str, retrieved_results: list, mode: Optional[str] = None,
                          search_response=None, parsed_query=None) -> RagAnswer:
        """Summarise the results for the user.
        :param retrieved_results: ranked ResultItems shown on the results page
        :param search_response: SearchResponse (totals, price filter info), improved mode only
        :param parsed_query: ParsedQuery with the price constraint, improved mode only
        """
        mode = (mode or self.mode).lower()
        start = time.perf_counter()
        if mode == "baseline":
            answer = self._baseline(user_query, retrieved_results)
        else:
            answer = self._improved(user_query, retrieved_results, search_response, parsed_query)
        answer.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return answer

    # ------------------------------------------------------------------ baseline
    def _baseline(self, user_query: str, results: list, top_n: int = 20) -> RagAnswer:
        formatted = "\n".join(f"- PID: {r.pid}, Title: {r.title}" for r in results[:top_n])
        prompt = self.BASELINE_PROMPT.format(retrieved_results=formatted, user_query=user_query)
        answer = RagAnswer(text="", mode="baseline", prompt=prompt)
        if not self.has_key():
            answer.text = "RAG is not available. Check your credentials (.env file) or account limits."
            return answer
        try:
            answer.text = self._llm([{"role": "user", "content": prompt}])
            answer.used_llm = True
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            answer.text = "RAG is not available. Check your credentials (.env file) or account limits."
            return answer
        # Not part of the baseline itself: we only *observe* whether its answer is grounded,
        # to compare the two versions in the report.
        given = {r.pid: r for r in results[:top_n]}
        cited = PID_RE.findall(answer.text)
        answer.products = [given[p] for p in dict.fromkeys(cited) if p in given]
        unknown = [p for p in cited if p not in given]
        if unknown:
            answer.note = f"Check: the answer cites {len(unknown)} PID(s) that were not in the results ({', '.join(unknown[:2])})."
        return answer

    # ------------------------------------------------------------------ improved
    @staticmethod
    def _overview(results: list, total_found: int) -> str:
        """Facts about the shown results, computed in code (never by the LLM)."""
        prices = [r.selling_price for r in results if r.selling_price]
        ratings = [r.average_rating for r in results if r.average_rating]
        in_stock = sum(not r.out_of_stock for r in results)
        parts = [f"{total_found} matching products, {len(results)} shown"]
        if prices:
            parts.append(f"prices ₹{min(prices):,.0f}–₹{max(prices):,.0f}")
        if ratings:
            parts.append(f"ratings {min(ratings)}–{max(ratings)}")
        parts.append(f"{in_stock} of {len(results)} in stock")
        return ", ".join(parts)

    @staticmethod
    def _product_line(i: int, r) -> str:
        price = f"₹{r.selling_price:,.0f}" if r.selling_price else "price unknown"
        if r.actual_price and r.selling_price and r.actual_price > r.selling_price:
            price += f" (was ₹{r.actual_price:,.0f}, {r.discount:.0f}% off)" if r.discount else f" (was ₹{r.actual_price:,.0f})"
        rating = f"rating {r.average_rating}/5" if r.average_rating else "no rating"
        stock = "OUT OF STOCK" if r.out_of_stock else "in stock"
        attrs = "; ".join(f"{k}: {v}" for k, v in (r.key_attributes or {}).items())
        desc = (r.description or "").replace("\n", " ")
        desc = (desc[:140] + "…") if len(desc) > 140 else desc
        line = f"[P{i}] PID {r.pid} | {r.title} | brand: {r.brand or 'unknown'} | {r.sub_category or ''} | {price} | {rating} | {stock}"
        if attrs:
            line += f" | {attrs}"
        if desc:
            line += f" | {desc}"
        return line

    def _improved(self, user_query: str, results: list, search_response=None, parsed_query=None) -> RagAnswer:
        answer = RagAnswer(text="", mode="improved")
        budget = parsed_query.describe() if parsed_query is not None and parsed_query.has_price else ""

        # --- Improvement 2: decide in code whenever the LLM is not needed ---
        if not results:
            if search_response is not None and search_response.price_filtered:
                cheapest = search_response.cheapest_excluded
                answer.text = (f"{search_response.price_filtered} products match your words, but none is priced {budget}."
                               + (f" The cheapest one costs ₹{cheapest:,.0f}." if cheapest else ""))
            else:
                answer.text = ("No product contains all the words of your request, so there is nothing to recommend. "
                               "Try fewer or more general words.")
            answer.note = "Answered without the LLM (no results to summarise)."
            return answer
        if not self.has_key():
            answer.text = "AI summary is off: add GROQ_API_KEY to the .env file to enable it."
            answer.note = "Answered without the LLM (no API key)."
            return answer

        # --- Improvement 1: rich, compact context ---
        context = results[: self.top_n]
        total = search_response.total_found if search_response is not None else len(results)
        user_msg = self.USER_PROMPT.format(
            query=user_query,
            constraint=f"Budget: {budget} (already applied: every product below is within it)." if budget else "",
            overview=self._overview(results, total),
            products="\n".join(self._product_line(i, r) for i, r in enumerate(context, 1)),
        )
        answer.prompt = self.SYSTEM_PROMPT + "\n\n" + user_msg
        self.truncated = False
        try:
            text = self._llm([{"role": "system", "content": self.SYSTEM_PROMPT},
                              {"role": "user", "content": user_msg}])
            answer.used_llm = True
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            answer.text = "The AI summary is temporarily unavailable (API error or rate limit)."
            answer.note = str(e)[:120]
            return answer

        # --- Improvement 3: grounding check ---
        by_pid = {r.pid: r for r in context}
        by_label = {f"P{i}": r for i, r in enumerate(context, 1)}
        cited = []
        for pid in PID_RE.findall(text):
            if pid not in by_pid:
                # the model named a product it was not given -> do not show its answer
                # fall back on the search engine's own ranking: first in-stock result
                best = next((r for r in context if not r.out_of_stock), context[0])
                answer.text = (f"Top result in stock: {best.title}"
                               f"{' (' + best.brand + ')' if best.brand else ''}"
                               f"{f', ₹{best.selling_price:,.0f}' if best.selling_price else ''}"
                               f"{', rating ' + str(best.average_rating) if best.average_rating else ''}.")
                answer.note = "The AI answer mentioned a product that is not in the results, so it was replaced."
                answer.products = [best]
                return answer
            if by_pid[pid] not in cited:
                cited.append(by_pid[pid])
        if not cited:   # the model may cite only labels like [P2]
            for label in re.findall(r"\[(P\d+)\]", text):
                if label in by_label and by_label[label] not in cited:
                    cited.append(by_label[label])
        answer.text = text
        answer.products = [] if text.startswith(NO_MATCH) else cited
        if self.truncated:
            answer.note = "The answer was cut short by the model's token limit."
        return answer
