"""IRWA Part 4 - Flask web application: search UI, RAG summary and web analytics.

Run with:  python web_app.py   then open http://localhost:8088
"""
import os
import time
from json import JSONEncoder
from pathlib import Path

import httpagentparser  # parses the User-Agent header into browser / OS
from dotenv import load_dotenv
from flask import Flask, g, jsonify, redirect, render_template, request, session, url_for

from myapp.analytics.analytics_data import AnalyticsData
from myapp.analytics.dashboard import build_dashboard
from myapp.generation.rag import RAGGenerator
from myapp.search.query_parser import parse_query
from myapp.search.search_engine import DEFAULT_METHOD, RANKING_METHODS, SearchEngine

load_dotenv()  # take environment variables from .env


# *** for using method to_json in objects ***
def _default(self, obj):
    return getattr(obj.__class__, "to_json", _default.default)(obj)
_default.default = JSONEncoder().default
JSONEncoder.default = _default
# end lines ***for using method to_json in objects ***


# instantiate the Flask application
app = Flask(__name__)
# 'secret_key' signs the session cookie (falls back to a random key without a .env file)
app.secret_key = os.getenv("SECRET_KEY") or os.urandom(24).hex()
app.config["SESSION_COOKIE_NAME"] = os.getenv("SESSION_COOKIE_NAME", "irwa_session")

# Load the search engine ONCE at start-up: Part 3 ranker (Part 2 index + Part 1 data).
REPO_ROOT = Path(__file__).resolve().parent
print("Loading search engine (first start unzips data/processed_data.zip)...")
search_engine = SearchEngine(REPO_ROOT)
corpus = search_engine.corpus
analytics_data = AnalyticsData()   # in-memory star schema
rag_generator = RAGGenerator()


# ====================================================================== analytics hooks
def user_context() -> dict:
    """Visitor context stored on the session row: browser, OS, device type, IP, language."""
    ua = request.headers.get("User-Agent", "")
    agent = httpagentparser.detect(ua)
    ua_low = ua.lower()
    if agent.get("bot") or "bot" in ua_low or "spider" in ua_low:
        device = "Bot"
    elif "ipad" in ua_low or "tablet" in ua_low:
        device = "Tablet"
    elif "mobi" in ua_low or "android" in ua_low or "iphone" in ua_low:
        device = "Mobile"
    else:
        device = "Desktop"
    return {
        "browser": agent.get("browser", {}).get("name", "Unknown"),
        "browser_version": agent.get("browser", {}).get("version"),
        "os": agent.get("os", {}).get("name", "Unknown"),
        "device": device,
        # behind a proxy the real client IP is in X-Forwarded-For
        "ip": (request.headers.get("X-Forwarded-For") or request.remote_addr or "").split(",")[0].strip(),
        "language": (request.headers.get("Accept-Language") or "").split(",")[0] or None,
        "user_agent": ua,
    }


def is_prefetch() -> bool:
    """Browsers load pages in advance while the user types an address (Chrome marks
    these with 'Sec-Purpose: prefetch', older ones with 'Purpose: prefetch').
    Nobody has seen the page yet and the request carries no cookie, so counting it
    would create a fake visitor and session."""
    purpose = (request.headers.get("Sec-Purpose") or request.headers.get("Purpose") or "").lower()
    return "prefetch" in purpose or "prerender" in purpose


def TRACKED() -> bool:
    """Requests that count as page views: not static files, not tracking beacons,
    not browser prefetches."""
    return (request.endpoint not in (None, "static", "track_dwell", "track_outbound")
            and not is_prefetch())


@app.before_request
def start_tracking():
    """Runs before every route: identify visitor + physical session, start a timer."""
    if not TRACKED():
        return
    session.permanent = True   # keep the visitor cookie between browser restarts (31 days)
    g.t0 = time.perf_counter()
    g.visitor_id, g.session_id = analytics_data.resolve_session(session, user_context())
    g.query_id = None


@app.after_request
def log_request(response):
    """Runs after every route: one row in fact_requests per page served."""
    if TRACKED() and hasattr(g, "session_id"):
        analytics_data.save_request(
            session_id=g.session_id, visitor_id=g.visitor_id,
            path=request.full_path.rstrip("?"), endpoint=request.endpoint,
            method=request.method, status=response.status_code,
            duration_ms=(time.perf_counter() - g.t0) * 1000,
            referrer=request.referrer, query_id=g.query_id,
        )
    return response


# ====================================================================== pages
@app.route('/')
def index():
    """Search page: central search box + ranking method + button."""
    return render_template('index.html', page_title="Welcome",
                           methods=RANKING_METHODS, default_method=DEFAULT_METHOD)


@app.route('/search', methods=['GET'])
def search():
    """Search action: /search?q=women+silk+dress&method=bm25.
    GET means the back button returns to the same results and each results page
    has its own URL in the analytics."""
    search_query = request.args.get('q', '').strip()
    method = request.args.get('method', DEFAULT_METHOD)
    if not search_query:
        return redirect(url_for('index'))

    # Returning to the results ends the dwell time of the last opened result
    # (fallback when the browser did not send the 'left page' beacon).
    open_click = None if is_prefetch() else session.pop('open_click_id', None)
    if open_click:
        analytics_data.end_dwell(open_click, reason="back_to_results")

    # Query understanding: "silk dress under 500" -> search "silk dress", filter price <= 500
    parsed = parse_query(search_query)
    response = search_engine.search(parsed.text, method=method,
                                    min_price=parsed.min_price, max_price=parsed.max_price)
    results = response.results

    # Re-submitting the same URL (refresh / back button) is not a new query.
    # A browser prefetch is not a query either (nobody has seen the results yet).
    if is_prefetch():
        query_id = None
    elif session.get('last_search_url') == request.full_path and session.get('last_query_id') in analytics_data.dim_queries:
        query_id = session['last_query_id']
    else:
        query_id = analytics_data.save_query(
            session_id=g.session_id, text=search_query, method=response.method,
            total_found=response.total_found, shown_pids=[r.pid for r in results],
            elapsed_ms=response.elapsed_ms,
            stems=search_engine.ranker.terms(parsed.text),   # Part 1 preprocessing
            searched_text=parsed.text)
    g.query_id = query_id
    if query_id:
        session['last_query_id'] = query_id
        session['last_search_url'] = request.full_path   # for "Back to results"

    # RAG summary of the results (improved version by default; ?rag=baseline for the original)
    rag_response = rag_generator.generate_response(
        search_query, results, mode=request.args.get('rag'),
        search_response=response, parsed_query=parsed)

    return render_template('results.html', results_list=results, page_title="Results",
                           found_counter=response.total_found, rag_response=rag_response,
                           search_query=search_query, method=response.method,
                           methods=RANKING_METHODS, elapsed_ms=response.elapsed_ms,
                           duplicates_hidden=response.duplicates_hidden,
                           budget=parsed.describe(), price_filtered=response.price_filtered,
                           searched_as=parsed.text if parsed.text.lower() != search_query.lower() else None,
                           search_id=query_id)


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """Document details page. Opened from the results as
    /doc_details?pid=...&search_id=<query id>&rank=<position>, which is how a click
    is linked to its query and ranking position."""
    pid = request.args.get("pid", "")
    doc = corpus.get(pid)
    if doc is None:
        return render_template('index.html', page_title="Not found", methods=RANKING_METHODS,
                               default_method=DEFAULT_METHOD), 404

    rank = request.args.get("rank", type=int)
    query_id = request.args.get("search_id")
    click_id = None
    if not is_prefetch():   # a prefetched page has not been opened by the user
        analytics_data.register_document(doc)
        click_id = analytics_data.save_click(g.session_id, pid, query_id, rank)
        g.query_id = analytics_data.fact_clicks[click_id]["query_id"]
        session['open_click_id'] = click_id

    return render_template('doc_details.html', doc=doc, rank=rank, page_title=doc.title,
                           back_url=session.get('last_search_url'), click_id=click_id)


@app.route('/rag_compare', methods=['GET'])
def rag_compare():
    """Baseline vs improved RAG for the same query, side by side (for the report).
    Example: /rag_compare?q=women+silk+dress+under+1000&method=custom_adjusted"""
    search_query = request.args.get('q', '').strip()
    method = request.args.get('method', DEFAULT_METHOD)
    answers, response, parsed = {}, None, None
    if search_query:
        parsed = parse_query(search_query)
        # the baseline uses the original pipeline: the raw query, no price filter
        raw = search_engine.search(search_query, method=method)
        response = search_engine.search(parsed.text, method=method,
                                        min_price=parsed.min_price, max_price=parsed.max_price)
        answers["baseline"] = rag_generator.generate_response(search_query, raw.results, mode="baseline")
        answers["improved"] = rag_generator.generate_response(search_query, response.results, mode="improved",
                                                              search_response=response, parsed_query=parsed)
        answers["baseline"].found = raw.total_found
        answers["improved"].found = response.total_found
    return render_template('rag_compare.html', page_title="RAG comparison", search_query=search_query,
                           method=method, methods=RANKING_METHODS, answers=answers, parsed=parsed)


# ====================================================================== tracking endpoints
@app.route('/track/dwell', methods=['POST'])
def track_dwell():
    """Called by the details page (navigator.sendBeacon) when the page is left or closed.
    Works even if the user never comes back to the results page."""
    click_id = request.form.get("click_id") or (request.get_json(silent=True) or {}).get("click_id")
    if click_id:
        analytics_data.end_dwell(click_id, reason="left_page")
    return ("", 204)


@app.route('/track/outbound', methods=['POST'])
def track_outbound():
    """Called when the user follows 'View on original site' from the details page."""
    click_id = request.form.get("click_id")
    if click_id:
        analytics_data.save_outbound(click_id)
    return ("", 204)


# ====================================================================== analytics pages
@app.route('/dashboard', methods=['GET'])
def dashboard():
    """Analytics dashboard: KPIs, charts and tables computed in myapp/analytics/dashboard.py."""
    data = build_dashboard(analytics_data, corpus,
                           method_labels={k: label for k, (label, _) in RANKING_METHODS.items()})
    return render_template('dashboard.html', page_title="Dashboard", d=data)


@app.route('/analytics/export.json', methods=['GET'])
def export_analytics():
    """All analytics tables as JSON (used for the report and for debugging)."""
    return jsonify(analytics_data.export())


if __name__ == "__main__":
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG"))