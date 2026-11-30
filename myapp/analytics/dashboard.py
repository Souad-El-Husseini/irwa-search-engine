"""Turns the star-schema tables of AnalyticsData into the numbers shown on /dashboard.

Everything here is plain Python over the in-memory tables (no plotting library):
the dashboard template receives ready-made KPIs, chart series and table rows, and
draws the charts in the browser with Chart.js. Keeping the computation here makes
every number testable and easy to explain in the report.
"""
from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Dict, List, Optional

from myapp.analytics.analytics_data import AnalyticsData, MAX_DWELL_SECONDS

DWELL_BUCKETS = [(0, 5, "< 5 s"), (5, 15, "5–15 s"), (15, 30, "15–30 s"),
                 (30, 60, "30–60 s"), (60, 180, "1–3 min"), (180, None, "> 3 min")]


def _pct(part: float, whole: float) -> Optional[float]:
    return round(100 * part / whole, 1) if whole else None


def _series(counter: Counter, order: Optional[List] = None) -> Dict[str, list]:
    """{'labels': [...], 'values': [...]} for Chart.js, in the given order or by count."""
    keys = order if order is not None else [k for k, _ in counter.most_common()]
    return {"labels": [str(k) for k in keys], "values": [counter.get(k, 0) for k in keys]}


def build_dashboard(a: AnalyticsData, corpus: dict, method_labels: Dict[str, str]) -> dict:
    """Compute every KPI, chart series and table of the dashboard."""
    requests = list(a.fact_requests.values())
    clicks = list(a.fact_clicks.values())
    sessions = list(a.dim_sessions.values())
    visitors = list(a.dim_visitors.values())
    queries = list(a.dim_queries.values())
    missions = list(a.dim_missions.values())

    result_clicks = [c for c in clicks if c["query_id"]]          # clicks that came from a results page
    dwell = [c["dwell_seconds"] for c in clicks
             if c["dwell_seconds"] is not None and c["dwell_seconds"] <= MAX_DWELL_SECONDS]
    clicked_queries = [q for q in queries if q["clicks"] > 0]
    returning = [v for v in visitors if v["sessions"] > 1]
    ranks = [c["rank"] for c in result_clicks if c["rank"]]

    # ------------------------------------------------------------------ KPIs
    kpis = [
        {"label": "Visitors", "value": len(visitors),
         "note": f"{len(returning)} returning"},
        {"label": "Sessions", "value": len(sessions),
         "note": f"{round(mean([s['requests'] for s in sessions]), 1) if sessions else 0} pages per session"},
        {"label": "Searches", "value": len(queries),
         "note": f"{round(len(queries) / len(sessions), 1) if sessions else 0} per session"},
        {"label": "Click-through rate", "value": f"{_pct(len(clicked_queries), len(queries)) or 0}%",
         "note": "searches with at least one click"},
        {"label": "Zero-result rate", "value": f"{_pct(sum(q['zero_results'] for q in queries), len(queries)) or 0}%",
         "note": "searches that found nothing"},
        {"label": "Average click position", "value": round(mean(ranks), 1) if ranks else "—",
         "note": "1 = first result"},
        {"label": "Median dwell time", "value": f"{round(median(dwell), 1)} s" if dwell else "—",
         "note": f"over {len(dwell)} closed clicks"},
        {"label": "Outbound clicks", "value": sum(c["outbound"] for c in clicks),
         "note": f"{_pct(sum(c['outbound'] for c in clicks), len(clicks)) or 0}% of product views"},
    ]

    # ------------------------------------------------------------------ charts
    charts = {}
    rank_counts = Counter(ranks)
    max_rank = max(rank_counts) if rank_counts else 10
    charts["clicks_by_rank"] = _series(rank_counts, list(range(1, max(10, max_rank) + 1)))

    # ranking methods: searches, CTR and mean click position per method
    by_method = {}
    for key, label in method_labels.items():
        qs = [q for q in queries if q["method"] == key]
        cs = [c for c in result_clicks if c["method"] == key and c["rank"]]
        by_method[label] = {
            "searches": len(qs),
            "ctr": _pct(sum(q["clicks"] > 0 for q in qs), len(qs)) or 0,
            "avg_rank": round(mean([c["rank"] for c in cs]), 1) if cs else None,
        }
    charts["methods"] = {"labels": list(by_method),
                         "searches": [m["searches"] for m in by_method.values()],
                         "ctr": [m["ctr"] for m in by_method.values()]}

    charts["query_length"] = _series(Counter(q["n_terms"] for q in queries),
                                     list(range(1, max([q["n_terms"] for q in queries] + [5]) + 1)))

    def bucket(s):
        for lo, hi, name in DWELL_BUCKETS:
            if s >= lo and (hi is None or s < hi):
                return name
    charts["dwell"] = _series(Counter(bucket(s) for s in dwell), [b[2] for b in DWELL_BUCKETS])

    charts["hours"] = _series(Counter(r["hour"] for r in requests), list(range(24)))
    charts["browsers"] = _series(Counter(s["browser"] for s in sessions))
    charts["os"] = _series(Counter(s["os"] for s in sessions))
    charts["devices"] = _series(Counter(s["device"] for s in sessions))

    q_per_mission = Counter(m["n_queries"] for m in missions)
    charts["queries_per_mission"] = _series(q_per_mission, sorted(q_per_mission) or [1])
    m_per_session = Counter(Counter(m["session_id"] for m in missions).values())
    charts["missions_per_session"] = _series(m_per_session, sorted(m_per_session) or [1])

    # ------------------------------------------------------------------ tables
    top_queries = Counter(q["text"].lower() for q in queries).most_common(10)
    # words actually searched (after removing budgets/fillers and "man" -> "men")
    top_terms = Counter(t for q in queries for t in q.get("search_terms", q["terms"])).most_common(15)
    zero_queries = Counter(q["text"].lower() for q in queries if q["zero_results"]).most_common(10)

    doc_clicks = Counter(c["pid"] for c in clicks)
    top_docs = []
    for pid, n in doc_clicks.most_common(10):
        doc = corpus.get(pid)
        doc_dwell = [c["dwell_seconds"] for c in clicks if c["pid"] == pid and c["dwell_seconds"] is not None]
        top_docs.append({"pid": pid, "title": doc.title if doc else pid,
                         "brand": doc.brand if doc else None, "clicks": n,
                         "avg_dwell": round(mean(doc_dwell), 1) if doc_dwell else None})
    top_brands = Counter((a.dim_documents.get(c["pid"], {}).get("brand") or "No brand")
                         for c in clicks).most_common(8)
    top_categories = Counter((a.dim_documents.get(c["pid"], {}).get("sub_category") or "Unknown")
                             for c in clicks).most_common(8)

    pages = []
    for endpoint, rows in sorted(Counter(r["endpoint"] for r in requests).items(), key=lambda kv: -kv[1]):
        times = [r["duration_ms"] for r in requests if r["endpoint"] == endpoint]
        pages.append({"endpoint": endpoint, "requests": rows,
                      "avg_ms": round(mean(times), 1), "max_ms": round(max(times), 1)})

    mission_stats = {
        "missions": len(missions),
        "research": len({m["research_mission_id"] for m in missions}),
        "linked": sum(m["research_mission_id"] != m["mission_id"] for m in missions),
        "refinements": sum(q["is_refinement"] for q in queries),
    }

    return {"has_data": bool(requests), "kpis": kpis, "charts": charts, "methods": by_method,
            "top_queries": top_queries, "top_terms": top_terms, "zero_queries": zero_queries,
            "top_docs": top_docs, "top_brands": top_brands, "top_categories": top_categories,
            "pages": pages, "mission_stats": mission_stats}
