# IRWA Part 4 — RAG, User Interface and Web Analytics

## Overview

Part 4 turns the search engine of Parts 1–3 into a Flask web application. It does not re-implement any earlier algorithm: the web app calls the Part 3 class `Part3Ranker` (`project_progress/part_3/part3_ranking.py`), which builds on the Part 2 inverted index and the Part 1 preprocessing. Part 4 adds:

- a **user interface**: search page, results page and product details page;
- a **RAG summary** of the results with an LLM (Groq API), in a baseline and an improved version;
- **web analytics**: data collection in an in-memory star schema and a dashboard.

How to install and start the app is described in the [main README](../../README.md#run-the-part-4-web-app).

## Code map

| File | Role |
|---|---|
| `web_app.py` | Flask routes, analytics hooks (`before_request` / `after_request`), tracking endpoints |
| `myapp/search/search_engine.py` | `SearchEngine.search(query, method, top_k, min_price, max_price)`: loads `Part3Ranker` once, ranks, groups identical listings, applies the price filter |
| `myapp/search/query_parser.py` | Query understanding: price limits, filler words ("show me"), gender words ("man" → "men") |
| `myapp/search/load_corpus.py`, `objects.py` | Product table → `Document` / `ResultItem` objects |
| `myapp/generation/rag.py` | `RAGGenerator`: baseline (course template) and improved RAG |
| `myapp/analytics/analytics_data.py` | Star schema tables, visitors, sessions, queries, clicks, dwell time, missions |
| `myapp/analytics/dashboard.py` | KPIs, chart series and tables for `/dashboard` |
| `templates/*.html` | Pages (Bootstrap 4, Chart.js for the dashboard) |

## Search engine in the web app

- **One general search function** receives the query string, the ranking method chosen in the UI and optional price limits.
- **Ranking methods** (dropdown): Smart Shopper Adjusted (default, our best Part 3 method), Smart Shopper, BM25, TF-IDF + cosine, Word2Vec + cosine. All share the Part 2 AND candidate set.
- **Start-up vs request:** the index, IDF and norms are built once at start-up (~30 s); a search then takes ~20 ms. Word2Vec is trained only the first time it is selected (~1 min).
- **Identical listings:** 820 rows are exact copies of another listing (same title, description, brand, seller, price and details). Only the best-ranked copy is shown, with "+N identical listings".
- **Generic titles:** only 5,953 distinct titles for 28,080 products, so each result shows its brand and up to four attributes (colour, fabric, pattern, fit) to tell products apart.
- **Query understanding** (`query_parser.py`): "silk dress under 1000" searches "silk dress" and filters price ≤ ₹1,000; "show me …", "search for …" are removed; "man/ladies/men's" become "men/women", the words used in product titles. The results page shows "Searched for: …" when the query was rewritten.

## RAG

`/rag_compare?q=...` shows both versions side by side, with the prompts sent.

| | Baseline (course template) | Improved |
|---|---|---|
| Context | PID + title of 20 results | Top 8 with brand, price, discount, rating, stock, attributes, short description + an overview computed in Python |
| Price queries | Raw query → usually 0 results | Price words removed and applied as a filter |
| No results / nothing in budget / no key | LLM called anyway | Answered in code, no LLM call |
| Answer check | None | Every cited PID must be in the context; otherwise replaced by the top in-stock result |
| Call settings | Defaults | temperature 0.2, max 2,048 tokens, low reasoning effort for gpt-oss models, 20 s timeout, 1 retry |

## Web analytics

**Collected:** every page request (path, status, server time, referrer, hour/weekday), visitors (31-day cookie), physical sessions (30-minute inactivity timeout), queries (raw terms, number of terms, order in session, method, results found, zero-result flag, refinement flag), clicks (product, query, rank), dwell time (browser beacon on `pagehide` + server fallback on return to results), outbound clicks to the original site, browser / OS / device / IP / language, missions and research missions.

**Not counted:** static files, tracking beacons, browser prefetches (`Sec-Purpose: prefetch`), and reloads of the same results URL.

**Star schema:** fact tables `fact_requests`, `fact_clicks`; dimensions `dim_visitors`, `dim_sessions`, `dim_queries`, `dim_documents`, `dim_missions`. All are kept in memory and reset when the server restarts; `/analytics/export.json` dumps them.

**Missions:** a query joins the most similar mission of its session if the Jaccard similarity of its stemmed terms with the mission's terms is ≥ 0.3; otherwise it starts a new one. A new mission is linked to a similar mission from the same visitor's earlier sessions (research mission).

**Dashboard** (`/dashboard`): 8 KPIs (visitors, sessions, searches, click-through rate, zero-result rate, average click position, median dwell time, outbound clicks), 10 charts (clicks by rank, ranking methods compared, query length, dwell time, hours, browsers, OS, devices, queries per mission, missions per session) and tables (top queries, terms, zero-result queries, most clicked products, brands, categories, server time per page). Each chart has a short explanation.

## Quick check after starting the app

1. Search "men brown pant" with BM25 → 56 products.
2. Search "man brown pant" → also 56, with "Searched for: men brown pant".
3. Search "women silk dress under 1000" → 32 products, price filter shown, AI summary (with a Groq key).
4. Open a product, wait a few seconds, go back; open `/dashboard` → the click, its rank and dwell time appear.
5. Open `/rag_compare?q=women+silk+dress+under+1000` → baseline finds 0 products, improved finds 32.

## Limitations

- Analytics live in memory; a restart loses them. No country/city lookup (local IPs have no location, and a GeoIP database would be needed to reproduce it).
- Missions use word overlap, so synonyms ("trousers" after "pants") start a new mission.
- The LLM does not always follow every rule (e.g. once proposed a cotton-blend alternative for a silk request, while saying so). The grounding check catches invented products, not invented facts about real ones.
- Retrieval is still strict AND from Part 2: queries with a word absent from the catalogue return nothing; the dashboard's zero-result table lists them.
