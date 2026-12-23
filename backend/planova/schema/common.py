"""Shared constants, enums, and geometric primitive models for Planova schemas."""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EPS: float = 1e-6
DOOR_CLEARANCE_M: float = 0.8
SCHEMA_VERSION: str = "0.1.0"
HEX_COLOUR_RE: re.Pattern[str] = re.compile(r"^#[0-9A-Fa-f]{6}$")

RotationDeg = Literal[0, 90, 180, 270]


class PlanovaModel(BaseModel):
    """Base model forbidding unexpected fields and validating assignments."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Direction(str, Enum):
    """Cardinal compass direction."""

    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"


class RoomType(str, Enum):
    """Supported residential room categories."""

    BEDROOM = "bedroom"
    BATHROOM = "bathroom"
    KITCHEN = "kitchen"
    LIVING = "living"
    DINING = "dining"
    HALL = "hall"
    STAIRCASE = "staircase"
    STUDY = "study"
    POOJA = "pooja"
    BALCONY = "balcony"
    STORE = "store"
    UTILITY = "utility"
    GARAGE = "garage"
    OTHER = "other"


class WallKind(str, Enum):
    """Classification of a wall segment."""

    EXTERIOR = "exterior"
    INTERIOR = "interior"


class DoorSwing(str, Enum):
    """Supported door opening mechanisms."""

    LEFT = "left"
    RIGHT = "right"
    DOUBLE = "double"
    SLIDING = "sliding"


class StairShape(str, Enum):
    """Supported staircase footprint templates."""

    STRAIGHT = "straight"
    L_SHAPED = "l_shaped"


class RoofType(str, Enum):
    """Supported roof geometry types."""

    FLAT = "flat"
    GABLE = "gable"


class MaterialKind(str, Enum):
    """Surface category a material applies to."""

    WALL = "wall"
    FLOOR = "floor"
    CEILING = "ceiling"
    ROOF = "roof"
    FURNITURE = "furniture"


class LightType(str, Enum):
    """Supported interior light fixture types."""

    CEILING = "ceiling"
    LAMP = "lamp"
    SPOT = "spot"


class Style(str, Enum):
    """High-level architectural or interior style tag."""

    MODERN = "modern"
    TRADITIONAL = "traditional"
    MINIMALIST = "minimalist"
    CONTEMPORARY = "contemporary"
    CLASSIC = "classic"
    OTHER = "other"


class Point2D(PlanovaModel):
    """A 2D coordinate in metres on the plan (x east, y north)."""

    x: float
    y: float


class Rect(PlanovaModel):
    """An axis-aligned rectangle in metres."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @model_validator(mode="after")
    def _validate_positive_extent(self) -> Rect:
        if self.max_x <= self.min_x + EPS:
            raise ValueError("Rect max_x must be greater than min_x.")
        if self.max_y <= self.min_y + EPS:
            raise ValueError("Rect max_y must be greater than min_y.")
        return self


class Size3D(PlanovaModel):
    """Axis-aligned 3D bounding dimensions in metres."""

    width_m: float = Field(gt=0)
    depth_m: float = Field(gt=0)
    height_m: float = Field(gt=0)


class Setbacks(PlanovaModel):
    """Plot setback distances in metres on each side."""

    front: float = Field(default=0.0, ge=0)
    back: float = Field(default=0.0, ge=0)
    left: float = Field(default=0.0, ge=0)
    right: float = Field(default=0.0, ge=0)
