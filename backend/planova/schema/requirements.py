"""Pydantic schema for structured user requirements extracted by the LLM."""

from __future__ import annotations

from pydantic import Field

from planova.schema.common import Direction, PlanovaModel, RoomType, Style


class PlotRequirement(PlanovaModel):
    """Requested plot dimensions and orientation in metres."""

    width_m: float | None = Field(default=None, gt=0)
    length_m: float | None = Field(default=None, gt=0)
    facing: Direction | None = None


class RoomRequirement(PlanovaModel):
    """Requested count and preferences for a room type."""

    type: RoomType
    count: int = Field(ge=1)
    floor: int | None = Field(default=None, ge=0)
    preferred_area_m2: float | None = Field(default=None, gt=0)
    preferred_direction: Direction | None = None
    attached_to: str | None = None


class AdjacencyPreference(PlanovaModel):
    """Desired adjacency between two room types."""

    room_a: RoomType
    room_b: RoomType
    required: bool = False


class Requirements(PlanovaModel):
    """Structured design requirements produced from user text."""

    plot: PlotRequirement
    floors: int = Field(default=1, ge=1)
    rooms: list[RoomRequirement] = Field(default_factory=list)
    adjacency_preferences: list[AdjacencyPreference] = Field(default_factory=list)
    style: Style | None = None
    notes: str = ""
