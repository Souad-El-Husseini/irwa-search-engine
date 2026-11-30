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
| `myapp/search/search_engine.py` | `SearchEngine.search(query, method, top_k, min_price, max_price)`: loads `Part3Ranker` and exposes it to the web app |
| `myapp/search/query_parser.py` | Extracts price constraints and removes filler / gender terms before searching |
| `myapp/search/load_corpus.py` | Loads product rows and creates the `Document` objects used by the ranker |
| `myapp/search/objects.py` | Small `Document` and `ResultItem` data classes passed between search and templates |
| `myapp/generation/rag.py` | Baseline and improved RAG prompts, Groq calls, context construction and graceful fallback when no API key is configured |
| `myapp/analytics/analytics_data.py` | In-memory fact and dimension tables, visitor/session IDs, query missions, request/click tracking and JSON export |
| `myapp/analytics/dashboard.py` | Aggregates analytics tables into KPIs, chart series and dashboard tables |
| `templates/` | Jinja pages for search, results, product details, RAG comparison and analytics |
| `static/styles/custom.css` | Styling for result cards, product details and navigation |

## Search and ranking

The web app offers the ranking methods implemented in the earlier project parts:

- **TF-IDF** and the team's custom ranking methods are exposed through the Part 3 ranker.
- **BM25** and **Word2Vec** are also available through the same ranker.
- **Custom Adjusted** is the default method.

The query parser recognises price expressions such as `under 100`, `below 100`, `over 50`, and `between 50 and 100`. The extracted price range is applied as a filter, while filler terms are removed from the text sent to the search engine.

## RAG summary

The results page can generate a short summary grounded in the products returned by the search engine. Two versions are available:

1. **Baseline RAG** — the simpler course-template approach.
2. **Improved RAG** — a more structured prompt and product context intended to produce a more useful summary.

The LLM call uses the Groq API. The application remains usable without an API key: the search and analytics features still work, and the summary indicates that AI is disabled.

Set the following values in a local `.env` file in the repository root (do not commit this file):

```text
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
RAG_MODE=improved
```

`GROQ_MODEL` and `RAG_MODE` are optional. Use `RAG_MODE=baseline` to select the baseline version.

## Web analytics

Analytics are stored in memory while the Flask application is running. The implementation uses fact and dimension tables:

- request and click facts record page requests and result interactions;
- visitor, session, query, document and mission dimensions store the context for those events.

A session starts again after 30 minutes of inactivity. Query missions group searches that appear to share the same goal. The dashboard presents summary KPIs, charts and tables based on the collected events.

Available pages and endpoints:

| Route | Purpose |
|---|---|
| `/` | Search page |
| `/search?q=...` | Search results |
| `/doc_details?pid=...` | Product details |
| `/rag_compare?q=...` | Compare baseline and improved RAG |
| `/dashboard` | Web analytics dashboard |
| `/analytics/export.json` | Export the analytics tables as JSON |

Because analytics are held in memory, the collected events reset when the application restarts.

## Running and testing

From the repository root, activate the project's Python environment, install the packages from `requirements.txt`, and start the Flask application:

```powershell
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
python web_app.py
```

The application runs locally at `http://127.0.0.1:8088`. The first start may take longer while the search index and corpus are prepared.

The project also includes the existing Part 2 and Part 3 tests under `tests/`. Run them from the repository root with:

```powershell
python -m unittest discover -s tests -v
```

## Limitations

- Analytics are in-memory and are not persistent across server restarts.
- RAG summaries require a valid Groq API key; without one, the rest of the application remains available.
- The first Word2Vec search can take longer because the model needs to be trained.
