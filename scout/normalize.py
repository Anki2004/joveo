"""Deterministic data handling: salary normalization, dedupe, skill merging, stats.
Numbers in the brief come from here, never from the LLM."""
import re
import statistics
from collections import Counter

# approx FX to INR is NOT used: we keep each posting's currency by country and
# only compare within one currency (the market's local one).
COUNTRY_CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR"}

HOURS_PER_YEAR = 2080
SANE_ANNUAL = {"INR": (60_000, 10_00_00_000), "default": (8_000, 2_000_000)}

SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "ts": "TypeScript", "typescript": "TypeScript",
    "py": "Python", "python3": "Python", "python": "Python",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "powerbi": "Power BI", "power bi": "Power BI", "power-bi": "Power BI",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "sql": "SQL", "mysql": "MySQL", "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "tableau": "Tableau", "react": "React", "reactjs": "React", "react.js": "React",
    "golang": "Go", "go": "Go", "c++": "C++", "cpp": "C++",
    "ai": "AI", "artificial intelligence": "AI",
    "pe": "Professional Engineer (PE)", "p.e.": "Professional Engineer (PE)",
    "professional engineer": "Professional Engineer (PE)",
    "eit": "Engineer in Training (EIT)", "e.i.t.": "Engineer in Training (EIT)",
    "engineer in training": "Engineer in Training (EIT)",
}


def canon_skill(s: str) -> str:
    """Display form: alias table first, else tidy the original (title-case only if all lowercase)."""
    s = s.strip()
    k = re.sub(r"\s+", " ", s.lower())
    if k in SKILL_ALIASES:
        return SKILL_ALIASES[k]
    return s.title() if s.islower() else s


def skill_key(s: str) -> str:
    """Grouping key: ignores case, spaces, hyphens and underscores, so 'Roadway Design' = 'Roadway design'
    and 'AutoCAD Civil 3D' = 'AutoCAD Civil3D'. Keeps + and # so 'C' and 'C++' stay apart."""
    return re.sub(r"[\s\-_]+", "", canon_skill(s).lower())


def annualize(p: dict, currency: str) -> float | None:
    """Return one annual figure (midpoint) or None. Handles hourly/monthly/garbage."""
    # Adzuna fills salary_is_predicted="1" with its own estimate: not employer-disclosed pay.
    if str(p.get("salary_is_predicted")) in ("1", "True", "true"):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [v for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    # Heuristic unit detection: Adzuna returns annual; other sources may not.
    if mid < 500:            # looks hourly
        mid *= HOURS_PER_YEAR
    elif mid < 8_000 and currency != "INR":  # looks monthly (below sane annual floor)
        mid *= 12
    lo_b, hi_b = SANE_ANNUAL.get(currency, SANE_ANNUAL["default"])
    if not (lo_b <= mid <= hi_b):
        return None
    return mid


def dedupe(postings: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in postings:
        key = (
            re.sub(r"\W+", "", (p.get("title") or "").lower()),
            re.sub(r"\W+", "", (p.get("company") or "").lower()),
            re.sub(r"\W+", "", (p.get("location") or "").lower()),
        )
        if p.get("id") in seen or key in seen:
            continue
        seen.add(p.get("id")); seen.add(key)
        out.append(p)
    return out


def quartiles(xs: list[float]) -> tuple[float, float, float]:
    xs = sorted(xs)
    if len(xs) < 4:
        return xs[0], statistics.median(xs), xs[-1]
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], q[1], q[2]


def compute_stats(postings: list[dict], skills_by_posting: dict[str, list[str]], currency: str) -> dict:
    n = len(postings)
    pay = [a for a in (annualize(p, currency) for p in postings) if a is not None]
    stats: dict = {
        "postings_analysed": n,
        "currency": currency,
        "pay_period": "annual",
        "pay_disclosed_count": len(pay),
        "pay_disclosed_share": round(len(pay) / n, 3) if n else 0.0,
    }
    if pay:
        p25, med, p75 = quartiles(pay)
        stats.update(salary_p25=round(p25), salary_median=round(med), salary_p75=round(p75))
    # recency
    ages = [p["age_days"] for p in postings if isinstance(p.get("age_days"), (int, float))]
    if ages:
        stats["median_age_days"] = round(statistics.median(ages), 1)
        stats["share_posted_last_14d"] = round(sum(a <= 14 for a in ages) / len(ages), 3)
    stats["top_employers"] = Counter(p["company"] for p in postings if p.get("company")).most_common(8)
    # skills: once per posting; aliases and case variants merged; show the most common spelling
    counts: Counter = Counter()
    forms: dict[str, Counter] = {}
    for sk in skills_by_posting.values():
        per_posting: dict[str, str] = {}
        for x in sk:
            if x and x.strip():
                per_posting.setdefault(skill_key(x), canon_skill(x))
        for key, disp in per_posting.items():
            counts[key] += 1
            forms.setdefault(key, Counter())[disp] += 1
    stats["top_skills"] = (
        [(forms[k].most_common(1)[0][0], c, round(c / n, 3)) for k, c in counts.most_common(15)] if n else []
    )
    stats["unique_employers"] = len({p.get("company") for p in postings if p.get("company")})
    return stats


def confidence_for(n_postings: int, sample_size: int, coverage: float | None = None) -> str:
    """Confidence tag set in code, not by the LLM. Thresholds are justified in WRITEUP.
    - evidence: >=30 postings behind the claim -> High, 10-29 -> Medium, <10 -> Low
    - small sample cap: whole run <30 postings -> at most Medium; <10 -> Low
    - coverage cap (pay claims only): share of postings that disclose pay
      <50% -> at most Medium; <20% -> Low (disclosing postings may not represent the market)"""
    level = 2 if n_postings >= 30 else 1 if n_postings >= 10 else 0
    if sample_size < 10:
        level = 0
    elif sample_size < 30:
        level = min(level, 1)
    if coverage is not None:
        if coverage < 0.2:
            level = 0
        elif coverage < 0.5:
            level = min(level, 1)
    return ("Low", "Medium", "High")[level]


def format_display(stats: dict) -> dict:
    """Pre-formatted strings the brief must reuse verbatim (commas, percents, currency code)."""
    cur = stats.get("currency", "")
    d: dict = {"pay_disclosed_share": f"{stats.get('pay_disclosed_share', 0):.0%}"}
    if "salary_median" in stats:
        d["salary_median"] = f"{cur} {stats['salary_median']:,}"
        d["salary_band"] = f"{cur} {stats['salary_p25']:,} - {stats['salary_p75']:,} (annual)"
    if "share_posted_last_14d" in stats:
        d["share_posted_last_14d"] = f"{stats['share_posted_last_14d']:.0%}"
    return d