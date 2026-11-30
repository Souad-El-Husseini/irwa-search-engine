"""In-memory web analytics for Part 4, organised as a star schema.

Fact tables (one row per event, the things we count):
    fact_requests  - every HTTP page request (search, details, dashboard, ...)
    fact_clicks    - every click on a search result, with its rank and dwell time

Dimension tables (the context the facts point to):
    dim_visitors   - one row per browser (long-lived cookie)
    dim_sessions   - one row per physical session (a "sit-down"; 30 min inactivity = new session)
    dim_queries    - one row per search submitted (terms, order in the session, results)
    dim_documents  - one row per product that was shown or clicked (title, brand, category)
    dim_missions   - one row per mission (queries with the same goal; see assign_mission)

Every table is a dict {id: row-dict}, so it can be turned into a pandas DataFrame
with `pd.DataFrame(table.values())` for the dashboard. Data lives in memory only
(allowed by the assignment); `export()` dumps everything to JSON for the report.
"""
from __future__ import annotations

import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

SESSION_TIMEOUT_MIN = 30       # inactivity that closes a physical session (common web-analytics default)
MAX_DWELL_SECONDS = 30 * 60    # longer "dwell" = tab left open, not reading; stored but flagged
MISSION_SIMILARITY = 0.3       # Jaccard of stemmed query terms needed to continue a mission


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def query_terms(text: str) -> List[str]:
    """Raw query words as the user typed them (lower-cased, punctuation removed).
    Kept separate from the stemmed index terms: analytics is about user behaviour."""
    return re.findall(r"\w+", (text or "").lower())


class AnalyticsData:
    """Holds the star-schema tables and the functions that fill them."""

    def __init__(self):
        self.fact_requests: Dict[str, dict] = {}
        self.fact_clicks: Dict[str, dict] = {}
        self.dim_visitors: Dict[str, dict] = {}
        self.dim_sessions: Dict[str, dict] = {}
        self.dim_queries: Dict[str, dict] = {}
        self.dim_documents: Dict[str, dict] = {}
        self.dim_missions: Dict[str, dict] = {}
        self._lock = threading.Lock()   # the dev server is single-threaded, but be safe

    # ------------------------------------------------------------------ visitors & sessions
    def resolve_session(self, cookie: dict, user_context: dict) -> tuple[str, str]:
        """Return (visitor_id, session_id) for this request, creating rows when needed.

        `cookie` is Flask's signed session cookie (a dict we may modify).
        A visitor keeps the same id across visits. A new physical session starts on
        the first request, or when the previous request was > SESSION_TIMEOUT_MIN ago.
        """
        now = now_utc()
        with self._lock:
            visitor_id = cookie.get("visitor_id")
            if visitor_id not in self.dim_visitors:
                visitor_id = visitor_id or new_id()
                self.dim_visitors[visitor_id] = {
                    "visitor_id": visitor_id, "first_seen": now, "sessions": 0,
                }
                cookie["visitor_id"] = visitor_id

            session_id = cookie.get("analytics_session_id")
            session = self.dim_sessions.get(session_id)
            expired = session is None or (now - session["last_seen"]).total_seconds() > SESSION_TIMEOUT_MIN * 60
            if expired:
                session_id = new_id()
                self.dim_visitors[visitor_id]["sessions"] += 1
                self.dim_sessions[session_id] = {
                    "session_id": session_id, "visitor_id": visitor_id,
                    "session_number": self.dim_visitors[visitor_id]["sessions"],  # 1st, 2nd... visit
                    "start": now, "last_seen": now,
                    "requests": 0, "queries": 0, "clicks": 0,
                    **user_context,   # browser, os, device, ip, language, ...
                }
                cookie["analytics_session_id"] = session_id
            self.dim_sessions[session_id]["last_seen"] = now
            self.dim_sessions[session_id]["requests"] += 1
            return visitor_id, session_id

    # ------------------------------------------------------------------ requests
    def save_request(self, session_id: str, visitor_id: str, path: str, endpoint: str,
                     method: str, status: int, duration_ms: float,
                     referrer: Optional[str] = None, query_id: Optional[str] = None) -> str:
        """One row in fact_requests for every page served (static files excluded)."""
        now = now_utc()
        request_id = new_id()
        with self._lock:
            self.fact_requests[request_id] = {
                "request_id": request_id, "timestamp": now,
                "session_id": session_id, "visitor_id": visitor_id,
                "path": path, "endpoint": endpoint, "method": method, "status": status,
                "duration_ms": round(duration_ms, 1), "referrer": referrer, "query_id": query_id,
                # time-of-day context, stored on the fact so the dashboard can group by it
                "hour": now.hour, "weekday": now.strftime("%A"), "date": now.date().isoformat(),
            }
        return request_id

    # ------------------------------------------------------------------ queries
    def save_query(self, session_id: str, text: str, method: str, total_found: int,
                   shown_pids: List[str], elapsed_ms: float, stems: Optional[List[str]] = None,
                   searched_text: Optional[str] = None) -> str:
        """One row in dim_queries per search submitted.
        `terms` / `n_terms` describe what the user TYPED (query length, refinements).
        `search_terms` are the words actually searched after query understanding (price
        words and fillers removed, "man" -> "men"): used for the "most frequent terms" report.
        `stems` are those words after the Part 1 preprocessing (used for missions)."""
        terms = query_terms(text)
        search_terms = query_terms(searched_text) if searched_text is not None else terms
        query_id = new_id()
        with self._lock:
            session = self.dim_sessions.get(session_id, {})
            session["queries"] = session.get("queries", 0) + 1
            previous = [q for q in self.dim_queries.values() if q["session_id"] == session_id]
            self.dim_queries[query_id] = {
                "query_id": query_id, "session_id": session_id, "timestamp": now_utc(),
                "text": text, "terms": terms, "n_terms": len(terms),
                "searched_text": searched_text if searched_text is not None else text,
                "search_terms": search_terms,
                "order_in_session": len(previous) + 1,           # 1st, 2nd... query of the sit-down
                "is_refinement": bool(previous) and bool(set(terms) & set(previous[-1]["terms"])),
                "method": method, "total_found": total_found, "zero_results": total_found == 0,
                "shown_pids": shown_pids, "elapsed_ms": round(elapsed_ms, 1),
                "stems": sorted(set(stems or terms)), "clicks": 0, "mission_id": None,
            }
            self._assign_mission(query_id)
        return query_id

    # ------------------------------------------------------------------ missions
    @staticmethod
    def _jaccard(a, b) -> float:
        a, b = set(a), set(b)
        return len(a & b) / len(a | b) if a | b else 0.0

    def _assign_mission(self, query_id: str) -> None:
        """Group queries with the same goal (called with the lock held).

        Mission (logical session): inside one physical session, a query continues the
        most similar mission of that session if the Jaccard similarity between its stemmed
        terms and the mission's terms is >= MISSION_SIMILARITY; otherwise it starts a
        new mission. Comparing with the mission's terms (not only the last query) lets a
        user come back to an earlier goal within the same sit-down.

        Research mission: when a NEW mission starts, it is linked to the most similar
        mission of the same visitor's EARLIER sessions (other sit-downs, possibly other
        days). Linked missions share a research_mission_id.
        """
        q = self.dim_queries[query_id]
        session = self.dim_sessions.get(q["session_id"], {})
        visitor_id = session.get("visitor_id")

        same_session = [m for m in self.dim_missions.values() if m["session_id"] == q["session_id"]]
        best, best_sim = None, 0.0
        for m in same_session:
            sim = self._jaccard(q["stems"], m["stems"])
            if sim > best_sim:
                best, best_sim = m, sim
        if best is not None and best_sim >= MISSION_SIMILARITY:
            mission = best
        else:
            mission_id = new_id()
            research_id = mission_id
            earlier = [m for m in self.dim_missions.values()
                       if m["visitor_id"] == visitor_id and m["session_id"] != q["session_id"]]
            if earlier:
                prev = max(earlier, key=lambda m: self._jaccard(q["stems"], m["stems"]))
                if self._jaccard(q["stems"], prev["stems"]) >= MISSION_SIMILARITY:
                    research_id = prev["research_mission_id"]
            mission = self.dim_missions[mission_id] = {
                "mission_id": mission_id, "session_id": q["session_id"], "visitor_id": visitor_id,
                "research_mission_id": research_id, "start": q["timestamp"],
                "query_ids": [], "stems": [], "n_queries": 0, "clicks": 0,
            }
        mission["query_ids"].append(query_id)
        mission["n_queries"] = len(mission["query_ids"])
        mission["stems"] = sorted(set(mission["stems"]) | set(q["stems"]))
        mission["end"] = q["timestamp"]
        q["mission_id"] = mission["mission_id"]
        q["mission_query_number"] = mission["n_queries"]   # 1 = first query of the mission
        q["similarity_to_mission"] = round(best_sim, 2)

    # ------------------------------------------------------------------ documents
    def register_document(self, doc) -> None:
        """Copy the descriptive fields of a product into dim_documents (once)."""
        if doc.pid not in self.dim_documents:
            self.dim_documents[doc.pid] = {
                "pid": doc.pid, "title": doc.title, "brand": doc.brand,
                "category": doc.category, "sub_category": doc.sub_category,
                "selling_price": doc.selling_price, "average_rating": doc.average_rating,
            }

    # ------------------------------------------------------------------ clicks & dwell time
    def save_click(self, session_id: str, pid: str, query_id: Optional[str],
                   rank: Optional[int]) -> str:
        """A result was opened. Dwell time starts now and ends with end_dwell()."""
        click_id = new_id()
        with self._lock:
            query = self.dim_queries.get(query_id) if query_id else None
            if query:
                query["clicks"] += 1
                if query.get("mission_id") in self.dim_missions:
                    self.dim_missions[query["mission_id"]]["clicks"] += 1
            if session_id in self.dim_sessions:
                self.dim_sessions[session_id]["clicks"] += 1
            self.fact_clicks[click_id] = {
                "click_id": click_id, "timestamp": now_utc(),
                "session_id": session_id, "pid": pid,
                "query_id": query["query_id"] if query else None,   # None = page opened directly
                "rank": rank, "method": query["method"] if query else None,
                "dwell_seconds": None, "dwell_end": None, "outbound": False,
            }
        return click_id

    def end_dwell(self, click_id: str, reason: str) -> Optional[float]:
        """Close the dwell time of a click (first call wins).
        reason = 'left_page' (page hidden/closed, sent by the browser) or 'back_to_results'."""
        with self._lock:
            click = self.fact_clicks.get(click_id)
            if not click or click["dwell_seconds"] is not None:
                return None
            seconds = (now_utc() - click["timestamp"]).total_seconds()
            click["dwell_seconds"] = round(seconds, 1)
            click["dwell_end"] = reason
            click["dwell_capped"] = seconds > MAX_DWELL_SECONDS
            return seconds

    def save_outbound(self, click_id: str) -> None:
        """The user followed 'View on original site' from the details page:
        the strongest signal of interest we can observe (closest to a purchase)."""
        with self._lock:
            if click_id in self.fact_clicks:
                self.fact_clicks[click_id]["outbound"] = True

    # ------------------------------------------------------------------ helpers
    def has_data(self) -> bool:
        return bool(self.fact_requests)

    def table_sizes(self) -> Dict[str, int]:
        return {name: len(getattr(self, name)) for name in
                ("fact_requests", "fact_clicks", "dim_visitors", "dim_sessions",
                 "dim_queries", "dim_documents", "dim_missions")}

    def top_documents(self, n: int = 10) -> List[tuple[str, int]]:
        counts: Dict[str, int] = {}
        for c in self.fact_clicks.values():
            counts[c["pid"]] = counts.get(c["pid"], 0) + 1
        return sorted(counts.items(), key=lambda kv: -kv[1])[:n]

    def export(self) -> Dict[str, Any]:
        """All tables as JSON-friendly lists (datetimes as ISO strings)."""
        def clean(row):
            return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()}
        with self._lock:
            return {name: [clean(r) for r in getattr(self, name).values()]
                    for name in self.table_sizes()}
