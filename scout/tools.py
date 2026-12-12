"""Jobs API tool (Adzuna). Returns JSON string so the LLM/tool loop stays simple.
Handles timeouts, 429s, and errors with retry + a structured error payload (never raises)."""
import json
import os
import time
from datetime import datetime, timezone

import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PER_PAGE = 50


def _age_days(created: str | None) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        return round((datetime.now(timezone.utc) - dt).total_seconds() / 86400, 1)
    except ValueError:
        return None


def _get(url: str, params: dict, tries: int = 3) -> dict:
    last = ""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            last = type(e).__name__
            time.sleep(2 ** i)
        except requests.HTTPError as e:
            return {"_error": f"HTTP {e.response.status_code}"}
    return {"_error": f"gave up after {tries} tries: {last}"}


@tool
def search_jobs(title: str, where: str, country: str = "us", max_days_old: int = 30, pages: int = 2) -> str:
    """Search real job postings on Adzuna.

    Args:
        title: job title or keywords, e.g. "data analyst".
        where: city/state/region, e.g. "Bangalore". Empty string for nationwide.
        country: 2-letter code: in, us, gb, au, ca, de, fr.
        max_days_old: only postings newer than this many days.
        pages: number of 50-result pages to pull (1-5).
    Returns JSON: {"total_available": int, "postings": [...], "error": str|None}
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return json.dumps({"total_available": 0, "postings": [], "error": "missing ADZUNA_APP_ID/KEY"})
    out, total, err = [], 0, None
    for page in range(1, max(1, min(pages, 5)) + 1):
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": PER_PAGE,
                  "what": title, "max_days_old": max_days_old, "content-type": "application/json"}
        if where:
            params["where"] = where
        data = _get(BASE.format(country=country, page=page), params)
        if "_error" in data:
            err = data["_error"]
            break
        total = data.get("count", total)
        results = data.get("results", [])
        for j in results:
            out.append({
                "id": str(j.get("id")),
                "title": j.get("title", ""),
                "company": (j.get("company") or {}).get("display_name", ""),
                "location": (j.get("location") or {}).get("display_name", ""),
                "salary_min": j.get("salary_min"),
                "salary_max": j.get("salary_max"),
                "salary_is_predicted": j.get("salary_is_predicted"),
                "age_days": _age_days(j.get("created")),
                "description": (j.get("description") or "")[:600],
            })
        if len(results) < PER_PAGE:
            break
    return json.dumps({"total_available": total, "postings": out, "error": err})
