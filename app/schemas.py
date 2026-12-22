"""Pydantic request/response schemas for the JSON API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field


# '' is no slug: `?category=` reads it as "all", and no /models/ URL can name it. The admin forms
# refuse it already, because FastAPI reads an empty form field as a missing one.
Slug = Annotated[str, Field(min_length=1)]


class VoteIn(BaseModel):
    comparison_id: int
    winner: str = Field(pattern="^(a|b|tie|bad)$")


class KVoteIn(BaseModel):
    ballot_id: int
    best_output_id: int | None = None


class FlagIn(BaseModel):
    output_id: int
    reason: str = Field(default="not_the_organism", pattern="^(not_the_organism|failed|other)$")


class CategoryIn(BaseModel):
    slug: Slug
    name: str
    description: str = ""


class CriterionIn(BaseModel):
    slug: str
    name: str
    description: str = ""


class GeneratorIn(BaseModel):
    slug: Slug
    name: str
    description: str = ""
    kind: str = "model"
    is_anonymous: bool = True  # set on creation only, like kind and description
    # The arena vote pool is an allowlist over paradigms (config.ARENA_VOTE_PARADIGMS): a
    # generator without one is never served for voting. See ingest.upsert_generator.
    paradigm: str | None = None


class TaskIn(BaseModel):
    category: str  # category slug
    title: str
    prompt: str
    criteria_note: str = ""
