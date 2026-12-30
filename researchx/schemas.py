from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel


class Plan(BaseModel):
    standalone: str
    searches: list[str]


class Evidence(BaseModel):
    source: int
    quote: str


class Claim(BaseModel):
    topic: str
    statement: str
    evidence: list[Evidence]


class Draft(BaseModel):
    claims: list[Claim]


class Review(BaseModel):
    supported_indices: list[int]


class GapDecision(BaseModel):
    index: int
    classification: Literal[
        "reported_limitation",
        "unanswered_author_plan",
        "distinct_proposed_experiment",
        "already_reported",
        "not_a_gap",
        "insufficient_evidence",
    ]


class GapReview(BaseModel):
    decisions: list[GapDecision]


@dataclass(frozen=True)
class Citation:
    name: str
    page: int
    quote: str
    passage: str


@dataclass(frozen=True)
class Finding:
    topic: str
    statement: str
    sources: tuple[Citation, ...]


@dataclass(frozen=True)
class Answer:
    findings: list[Finding]
    missing: list[str]
    rejected: int
