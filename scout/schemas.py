"""Pydantic models: LLM structured outputs + the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class IntakeDecision(BaseModel):
    """LLM judgement on whether the hiring request is clear enough to search."""
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    role: str = Field(description="Best-guess normalized role title, '' if unknown.")
    location: str = Field(description="Best-guess normalized location, '' if unknown.")
    country: str = Field(description="2-letter Adzuna country code (in, us, gb, au, ca...). Default 'us' if unknown.")
    seniority: Optional[str] = None
    remote: Optional[str] = Field(default=None, description="remote / onsite / hybrid / None")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted clarifying questions if not clear.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search.")
    where: str = Field(description="Location string for the API.")
    country: str
    max_days_old: int = 30
    target_postings: int = 100


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Distinct technical/professional skills named in the posting. Short canonical names.")
    relevant: bool = Field(description="False if posting is clearly NOT the requested role (e.g. sales ad for 'engineer').")


class BatchSkills(BaseModel):
    items: list[PostingSkills]


class Insight(BaseModel):
    finding: str
    topic: Literal["demand", "pay", "skills", "employers", "other"] = Field(
        default="other", description="What the finding is about. 'pay' for any salary claim.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="Your best guess; the system recomputes it from postings_behind.")
    postings_behind: int = Field(description="Number of postings supporting this finding.")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str = Field(description="e.g. 'INR 8-14 LPA (annual)'. Say 'Insufficient pay data' if so.")
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One line.")


class BriefNarrative(BaseModel):
    """What the LLM writes. All numbers it cites come from the computed stats we pass in."""
    summary: str = Field(description="2-3 sentences.")
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    retries_used: int
    assumptions: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    stats: dict   # computed in Python, not by the LLM
    narrative: BriefNarrative
    run_notes: RunNotes