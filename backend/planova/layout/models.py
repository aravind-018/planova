"""Solver-agnostic room specification and placed layout models for Planova.

These models form the domain contract between requirement parsing and any
future layout backend (deterministic subdivision, CP-SAT optimizer, or GNN)
without modifying the frozen ``planova.schema`` models.

Conventions:
- All dimensions, coordinates, and areas are in metres / square metres.
- Axis-aligned rectangles use ``planova.schema.common.Rect`` and CCW 4-corner
  polygons via ``planova.layout.geometry``.
- Derived values (``polygon``, ``width_m``, ``length_m``, ``area_m2``,
  ``aspect_ratio``, ``center``) are computed from ``bounds`` rather than stored.
- ``DEFAULT_ROOM_PROFILES`` provides practical residential planning defaults
  for layout generation only — NOT building-code or regulatory mandates.
- ``RoomType`` in ``planova.schema.common`` is frozen; specialized categories
  such as ``toilet`` or ``corridor`` are represented via ``subtype`` (e.g.
  ``room_type=RoomType.BATHROOM, subtype="toilet"`` or
  ``room_type=RoomType.HALL, subtype="corridor"``).
"""

from __future__ import annotations

import math
from typing import Any

from enum import Enum

from pydantic import Field, computed_field, field_validator, model_validator

from planova.layout.geometry import (
    polygon_to_rect,
    rect_area_m2,
    rect_dimensions,
    rect_to_polygon,
)
from planova.schema.building import Room
from planova.schema.common import (
    EPS,
    Direction,
    PlanovaModel,
    Point2D,
    Rect,
    RoomType,
    RotationDeg,
)
from planova.schema.requirements import Requirements


def _require_non_blank(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}.")
    return value


def _reject_bool_non_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    return float(value)


def _reject_bool_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    return value


class RoomZone(str, Enum):
    """Functional zoning category used by placement heuristics and scorers."""

    PUBLIC = "public"
    PRIVATE = "private"
    SERVICE = "service"
    CIRCULATION = "circulation"
    OUTDOOR = "outdoor"
    SPIRITUAL = "spiritual"
    OTHER = "other"


class DimensionRange(PlanovaModel):
    """Positive length or width bounds in metres."""

    min_m: float = Field(gt=0)
    max_m: float | None = Field(default=None, gt=0)

    @field_validator("min_m", "max_m", mode="before")
    @classmethod
    def _validate_finite(cls, value: Any, info: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_non_finite(value, info.field_name)

    @model_validator(mode="after")
    def _validate_order(self) -> DimensionRange:
        if self.max_m is not None and self.max_m < self.min_m - EPS:
            raise ValueError(
                f"DimensionRange max_m ({self.max_m}) must be >= min_m ({self.min_m})."
            )
        return self


class AreaRange(PlanovaModel):
    """Positive area bounds and optional target area in square metres."""

    min_m2: float = Field(gt=0)
    max_m2: float | None = Field(default=None, gt=0)
    target_m2: float | None = Field(default=None, gt=0)

    @field_validator("min_m2", "max_m2", "target_m2", mode="before")
    @classmethod
    def _validate_finite(cls, value: Any, info: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_non_finite(value, info.field_name)

    @model_validator(mode="after")
    def _validate_bounds(self) -> AreaRange:
        if self.max_m2 is not None and self.max_m2 < self.min_m2 - EPS:
            raise ValueError(
                f"AreaRange max_m2 ({self.max_m2}) must be >= min_m2 ({self.min_m2})."
            )
        if self.target_m2 is not None:
            if self.target_m2 < self.min_m2 - EPS:
                raise ValueError(
                    f"AreaRange target_m2 ({self.target_m2}) must be >= min_m2 ({self.min_m2})."
                )
            if self.max_m2 is not None and self.target_m2 > self.max_m2 + EPS:
                raise ValueError(
                    f"AreaRange target_m2 ({self.target_m2}) must be <= max_m2 ({self.max_m2})."
                )
        return self


class RoomDefaults(PlanovaModel):
    """Default planning profile for a room type (non-regulatory heuristic)."""

    zone: RoomZone
    area: AreaRange
    width: DimensionRange
    length: DimensionRange
    max_aspect_ratio: float = Field(ge=1.0)
    requires_exterior_wall: bool = False


# Planning defaults in metres / m2 — NOT regulatory building-code minimums.
DEFAULT_ROOM_PROFILES: dict[RoomType, RoomDefaults] = {
    RoomType.LIVING: RoomDefaults(
        zone=RoomZone.PUBLIC,
        area=AreaRange(min_m2=12.0, target_m2=20.0, max_m2=45.0),
        width=DimensionRange(min_m=3.0, max_m=8.0),
        length=DimensionRange(min_m=3.5, max_m=9.0),
        max_aspect_ratio=2.2,
        requires_exterior_wall=True,
    ),
    RoomType.BEDROOM: RoomDefaults(
        zone=RoomZone.PRIVATE,
        area=AreaRange(min_m2=9.0, target_m2=14.0, max_m2=30.0),
        width=DimensionRange(min_m=2.7, max_m=6.0),
        length=DimensionRange(min_m=3.0, max_m=6.5),
        max_aspect_ratio=2.0,
        requires_exterior_wall=True,
    ),
    RoomType.KITCHEN: RoomDefaults(
        zone=RoomZone.SERVICE,
        area=AreaRange(min_m2=5.0, target_m2=9.0, max_m2=20.0),
        width=DimensionRange(min_m=1.8, max_m=5.0),
        length=DimensionRange(min_m=2.4, max_m=5.5),
        max_aspect_ratio=2.2,
        requires_exterior_wall=True,
    ),
    RoomType.DINING: RoomDefaults(
        zone=RoomZone.PUBLIC,
        area=AreaRange(min_m2=6.0, target_m2=12.0, max_m2=25.0),
        width=DimensionRange(min_m=2.4, max_m=5.5),
        length=DimensionRange(min_m=2.4, max_m=6.0),
        max_aspect_ratio=2.2,
        requires_exterior_wall=False,
    ),
    RoomType.BATHROOM: RoomDefaults(
        zone=RoomZone.SERVICE,
        area=AreaRange(min_m2=2.5, target_m2=4.5, max_m2=12.0),
        width=DimensionRange(min_m=1.2, max_m=3.5),
        length=DimensionRange(min_m=1.8, max_m=4.0),
        max_aspect_ratio=2.5,
        requires_exterior_wall=False,
    ),
    RoomType.HALL: RoomDefaults(
        zone=RoomZone.CIRCULATION,
        area=AreaRange(min_m2=2.0, target_m2=6.0, max_m2=25.0),
        width=DimensionRange(min_m=1.0, max_m=6.0),
        length=DimensionRange(min_m=1.5, max_m=10.0),
        max_aspect_ratio=5.0,
        requires_exterior_wall=False,
    ),
    RoomType.STAIRCASE: RoomDefaults(
        zone=RoomZone.CIRCULATION,
        area=AreaRange(min_m2=3.6, target_m2=8.0, max_m2=20.0),
        width=DimensionRange(min_m=1.2, max_m=4.5),
        length=DimensionRange(min_m=3.0, max_m=6.0),
        max_aspect_ratio=3.5,
        requires_exterior_wall=False,
    ),
    RoomType.STUDY: RoomDefaults(
        zone=RoomZone.PRIVATE,
        area=AreaRange(min_m2=6.0, target_m2=10.0, max_m2=22.0),
        width=DimensionRange(min_m=2.2, max_m=5.0),
        length=DimensionRange(min_m=2.4, max_m=5.5),
        max_aspect_ratio=2.2,
        requires_exterior_wall=True,
    ),
    RoomType.POOJA: RoomDefaults(
        zone=RoomZone.SPIRITUAL,
        area=AreaRange(min_m2=2.0, target_m2=4.0, max_m2=12.0),
        width=DimensionRange(min_m=1.2, max_m=3.5),
        length=DimensionRange(min_m=1.5, max_m=3.5),
        max_aspect_ratio=2.0,
        requires_exterior_wall=False,
    ),
    RoomType.BALCONY: RoomDefaults(
        zone=RoomZone.OUTDOOR,
        area=AreaRange(min_m2=2.0, target_m2=6.0, max_m2=20.0),
        width=DimensionRange(min_m=1.2, max_m=6.0),
        length=DimensionRange(min_m=1.5, max_m=6.0),
        max_aspect_ratio=4.0,
        requires_exterior_wall=True,
    ),
    RoomType.STORE: RoomDefaults(
        zone=RoomZone.SERVICE,
        area=AreaRange(min_m2=1.5, target_m2=4.0, max_m2=15.0),
        width=DimensionRange(min_m=1.0, max_m=4.0),
        length=DimensionRange(min_m=1.2, max_m=4.5),
        max_aspect_ratio=2.5,
        requires_exterior_wall=False,
    ),
    RoomType.UTILITY: RoomDefaults(
        zone=RoomZone.SERVICE,
        area=AreaRange(min_m2=2.5, target_m2=5.0, max_m2=15.0),
        width=DimensionRange(min_m=1.2, max_m=4.0),
        length=DimensionRange(min_m=1.8, max_m=4.5),
        max_aspect_ratio=2.5,
        requires_exterior_wall=False,
    ),
    RoomType.GARAGE: RoomDefaults(
        zone=RoomZone.SERVICE,
        area=AreaRange(min_m2=12.5, target_m2=18.0, max_m2=45.0),
        width=DimensionRange(min_m=2.5, max_m=7.0),
        length=DimensionRange(min_m=5.0, max_m=8.0),
        max_aspect_ratio=2.6,
        requires_exterior_wall=True,
    ),
    RoomType.OTHER: RoomDefaults(
        zone=RoomZone.OTHER,
        area=AreaRange(min_m2=2.0, target_m2=6.0, max_m2=30.0),
        width=DimensionRange(min_m=1.2, max_m=6.0),
        length=DimensionRange(min_m=1.2, max_m=6.0),
        max_aspect_ratio=3.0,
        requires_exterior_wall=False,
    ),
}

# Maps common residential aliases absent from frozen RoomType to (RoomType, subtype).
ROOM_SUBTYPE_ALIASES: dict[str, tuple[RoomType, str]] = {
    "toilet": (RoomType.BATHROOM, "toilet"),
    "wc": (RoomType.BATHROOM, "wc"),
    "powder_room": (RoomType.BATHROOM, "powder_room"),
    "corridor": (RoomType.HALL, "corridor"),
    "foyer": (RoomType.HALL, "foyer"),
    "lobby": (RoomType.HALL, "lobby"),
    "pantry": (RoomType.STORE, "pantry"),
    "closet": (RoomType.STORE, "closet"),
    "storage": (RoomType.STORE, "storage"),
}


def default_profile_for(room_type: RoomType) -> RoomDefaults:
    """Return a copy of the default planning profile for ``room_type``."""
    try:
        validated = room_type if isinstance(room_type, RoomType) else RoomType(room_type)
    except ValueError as exc:
        raise ValueError(f"Unsupported room type: {room_type!r}.") from exc
    return DEFAULT_ROOM_PROFILES[validated].model_copy(deep=True)


class RoomSpec(PlanovaModel):
    """Specification of a single room to be placed by a layout engine."""

    id: str = Field(min_length=1)
    room_type: RoomType
    name: str = Field(min_length=1)
    subtype: str | None = None
    area: AreaRange
    width: DimensionRange
    length: DimensionRange
    max_aspect_ratio: float | None = Field(default=None, ge=1.0)
    floor_level: int | None = Field(default=None, ge=0)
    floor_locked: bool = False
    preferred_direction: Direction | None = None
    requires_exterior_wall: bool = False
    requires_connectivity: bool = True
    attached_to: str | None = None
    zone: RoomZone | None = None
    tags: tuple[str, ...] = ()
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "name")
    @classmethod
    def _validate_non_blank_text(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("subtype", "attached_to")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, info.field_name)

    @field_validator("max_aspect_ratio", mode="before")
    @classmethod
    def _validate_aspect_finite(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_non_finite(value, "max_aspect_ratio")

    @field_validator("floor_level", mode="before")
    @classmethod
    def _validate_floor_level_int(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_int(value, "floor_level")

    @model_validator(mode="after")
    def _validate_consistency(self) -> RoomSpec:
        if self.floor_locked and self.floor_level is None:
            raise ValueError(
                f"RoomSpec {self.id!r}: floor_locked=True requires floor_level to be set."
            )
        if self.width.max_m is not None and self.length.max_m is not None:
            max_possible_area = self.width.max_m * self.length.max_m
            if max_possible_area < self.area.min_m2 - EPS:
                raise ValueError(
                    f"RoomSpec {self.id!r}: max width*length ({max_possible_area:.4f} m2) "
                    f"is smaller than area.min_m2 ({self.area.min_m2:.4f} m2)."
                )
        if self.area.max_m2 is not None:
            min_possible_area = self.width.min_m * self.length.min_m
            if min_possible_area > self.area.max_m2 + EPS:
                raise ValueError(
                    f"RoomSpec {self.id!r}: min width*length ({min_possible_area:.4f} m2) "
                    f"exceeds area.max_m2 ({self.area.max_m2:.4f} m2)."
                )
        return self

    def effective_zone(self) -> RoomZone:
        """Return explicit ``zone`` or the default zone for ``room_type``."""
        if self.zone is not None:
            return self.zone
        return DEFAULT_ROOM_PROFILES[self.room_type].zone

    @classmethod
    def from_type(
        cls,
        room_id: str,
        room_type: RoomType,
        *,
        name: str | None = None,
        subtype: str | None = None,
        area: AreaRange | None = None,
        width: DimensionRange | None = None,
        length: DimensionRange | None = None,
        max_aspect_ratio: float | None = None,
        floor_level: int | None = None,
        floor_locked: bool = False,
        preferred_direction: Direction | None = None,
        requires_exterior_wall: bool | None = None,
        requires_connectivity: bool = True,
        attached_to: str | None = None,
        zone: RoomZone | None = None,
        tags: tuple[str, ...] = (),
        properties: dict[str, Any] | None = None,
    ) -> RoomSpec:
        """Construct a ``RoomSpec`` populated with planning defaults for ``room_type``."""
        profile = default_profile_for(room_type)
        display_name = (
            name
            if name is not None
            else (subtype.replace("_", " ").title() if subtype else room_type.value.title())
        )
        return cls(
            id=room_id,
            room_type=room_type,
            name=display_name,
            subtype=subtype,
            area=area if area is not None else profile.area,
            width=width if width is not None else profile.width,
            length=length if length is not None else profile.length,
            max_aspect_ratio=(
                max_aspect_ratio if max_aspect_ratio is not None else profile.max_aspect_ratio
            ),
            floor_level=floor_level,
            floor_locked=floor_locked,
            preferred_direction=preferred_direction,
            requires_exterior_wall=(
                requires_exterior_wall
                if requires_exterior_wall is not None
                else profile.requires_exterior_wall
            ),
            requires_connectivity=requires_connectivity,
            attached_to=attached_to,
            zone=zone if zone is not None else profile.zone,
            tags=tags,
            properties={} if properties is None else dict(properties),
        )


class PlacedRoom(PlanovaModel):
    """Axis-aligned room placed on a specific floor prior to/alongside wall extraction."""

    spec_id: str = Field(min_length=1)
    room_type: RoomType
    name: str = Field(min_length=1)
    subtype: str | None = None
    floor_level: int = Field(ge=0)
    floor_id: str | None = None
    bounds: Rect
    rotation_deg: RotationDeg = 0
    wall_ids: tuple[str, ...] = ()
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("spec_id", "name")
    @classmethod
    def _validate_non_blank_text(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("subtype", "floor_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, info.field_name)

    @field_validator("floor_level", mode="before")
    @classmethod
    def _validate_floor_level_int(cls, value: Any) -> Any:
        return _reject_bool_int(value, "floor_level")

    @field_validator("rotation_deg", mode="before")
    @classmethod
    def _validate_rotation(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 90, 180, 270):
            raise ValueError(f"rotation_deg must be one of (0, 90, 180, 270), got {value!r}.")
        return value

    @field_validator("bounds")
    @classmethod
    def _validate_bounds_finite(cls, value: Rect) -> Rect:
        for coord_name in ("min_x", "min_y", "max_x", "max_y"):
            _reject_bool_non_finite(getattr(value, coord_name), f"bounds.{coord_name}")
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def polygon(self) -> list[Point2D]:
        """Derived CCW 4-corner polygon computed from ``bounds``."""
        return rect_to_polygon(self.bounds)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def width_m(self) -> float:
        """Horizontal (X-axis) extent in metres."""
        return rect_dimensions(self.bounds)[0]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def length_m(self) -> float:
        """Vertical (Y-axis) extent in metres."""
        return rect_dimensions(self.bounds)[1]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def area_m2(self) -> float:
        """Derived floor area in square metres."""
        return rect_area_m2(self.bounds)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def aspect_ratio(self) -> float:
        """Longer side divided by shorter side (>= 1.0)."""
        w, length = rect_dimensions(self.bounds)
        return max(w, length) / min(w, length)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def center(self) -> Point2D:
        """Centroid coordinate in metres."""
        return Point2D(
            x=(self.bounds.min_x + self.bounds.max_x) * 0.5,
            y=(self.bounds.min_y + self.bounds.max_y) * 0.5,
        )

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            derived = ("polygon", "width_m", "length_m", "area_m2", "aspect_ratio", "center")
            if any(k in data for k in derived):
                return {k: v for k, v in data.items() if k not in derived}
        return data

    def to_schema_room(self) -> Room:
        """Convert this placed room into a ``planova.schema.building.Room``."""
        return Room(
            id=self.spec_id,
            type=self.room_type,
            name=self.name,
            polygon=self.polygon,
            wall_ids=list(self.wall_ids),
        )

    @classmethod
    def from_schema_room(
        cls,
        room: Room,
        floor_level: int,
        *,
        floor_id: str | None = None,
        rotation_deg: RotationDeg = 0,
        subtype: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> PlacedRoom:
        """Construct a ``PlacedRoom`` from an existing ``planova.schema.building.Room``."""
        bounds = polygon_to_rect(room.polygon)
        return cls(
            spec_id=room.id,
            room_type=room.type,
            name=room.name,
            subtype=subtype,
            floor_level=floor_level,
            floor_id=floor_id,
            bounds=bounds,
            rotation_deg=rotation_deg,
            wall_ids=tuple(room.wall_ids),
            properties={} if properties is None else dict(properties),
        )


class FloorLayoutSpec(PlanovaModel):
    """Buildable boundary and vertical metadata for one floor in a layout problem."""

    floor_id: str | None = None
    level: int = Field(ge=0)
    elevation_m: float = Field(default=0.0, ge=0)
    height_m: float = Field(default=3.0, gt=0)
    boundary: Rect

    @field_validator("floor_id")
    @classmethod
    def _validate_optional_floor_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, "floor_id")

    @field_validator("level", mode="before")
    @classmethod
    def _validate_level_int(cls, value: Any) -> Any:
        return _reject_bool_int(value, "level")

    @field_validator("elevation_m", "height_m", mode="before")
    @classmethod
    def _validate_heights_finite(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)


class FloorLayout(PlanovaModel):
    """Placed rooms on a single floor inside a buildable ``boundary``."""

    floor_id: str | None = None
    level: int = Field(ge=0)
    boundary: Rect
    rooms: list[PlacedRoom] = Field(default_factory=list)

    @field_validator("floor_id")
    @classmethod
    def _validate_optional_floor_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, "floor_id")

    @field_validator("level", mode="before")
    @classmethod
    def _validate_level_int(cls, value: Any) -> Any:
        return _reject_bool_int(value, "level")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_room_area_m2(self) -> float:
        """Sum of areas of all placed rooms on this floor in square metres."""
        return math.fsum(room.area_m2 for room in self.rooms)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def boundary_area_m2(self) -> float:
        """Area of the floor buildable boundary in square metres."""
        return rect_area_m2(self.boundary)

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "total_room_area_m2" in data or "boundary_area_m2" in data:
                return {
                    k: v
                    for k, v in data.items()
                    if k not in ("total_room_area_m2", "boundary_area_m2")
                }
        return data

    def room_by_id(self, room_id: str) -> PlacedRoom | None:
        """Return the placed room matching ``room_id``, or ``None``."""
        return next((room for room in self.rooms if room.spec_id == room_id), None)

    def to_schema_rooms(self) -> list[Room]:
        """Convert all placed rooms on this floor into ``schema.building.Room`` objects."""
        return [room.to_schema_room() for room in self.rooms]


def expand_requirements_to_room_specs(
    requirements: Requirements,
    *,
    id_prefix: str = "room",
    start_index: int = 1,
) -> list[RoomSpec]:
    """Expand structured ``Requirements`` into deterministic ``RoomSpec`` instances."""
    prefix = _require_non_blank(id_prefix, "id_prefix")
    idx = _reject_bool_int(start_index, "start_index")
    if idx < 0:
        raise ValueError(f"start_index must be non-negative, got {start_index!r}.")

    specs: list[RoomSpec] = []
    offset = 0
    for req in requirements.rooms:
        profile = default_profile_for(req.type)
        area = profile.area
        width = profile.width
        length = profile.length

        if req.preferred_area_m2 is not None:
            target = _reject_bool_non_finite(req.preferred_area_m2, "preferred_area_m2")
            if target <= 0.0:
                raise ValueError(f"preferred_area_m2 must be positive, got {target!r}.")
            min_m2 = min(area.min_m2, target)
            max_m2 = max(area.max_m2, target) if area.max_m2 is not None else None
            area = AreaRange(min_m2=min_m2, max_m2=max_m2, target_m2=target)
            if width.max_m is not None and length.max_m is not None:
                if width.max_m * length.max_m < target - EPS:
                    scale = math.sqrt(target / (width.max_m * length.max_m))
                    width = DimensionRange(min_m=width.min_m, max_m=width.max_m * scale)
                    length = DimensionRange(min_m=length.min_m, max_m=length.max_m * scale)
            if width.min_m * length.min_m > target + EPS:
                scale = math.sqrt(target / (width.min_m * length.min_m))
                width = DimensionRange(min_m=width.min_m * scale, max_m=width.max_m)
                length = DimensionRange(min_m=length.min_m * scale, max_m=length.max_m)

        for instance in range(1, req.count + 1):
            room_id = f"{prefix}_{idx + offset:03d}"
            offset += 1
            base_name = req.type.value.title()
            display_name = base_name if req.count == 1 else f"{base_name} {instance}"
            specs.append(
                RoomSpec.from_type(
                    room_id=room_id,
                    room_type=req.type,
                    name=display_name,
                    area=area,
                    width=width,
                    length=length,
                    floor_level=req.floor,
                    floor_locked=req.floor is not None,
                    preferred_direction=req.preferred_direction,
                    attached_to=req.attached_to,
                )
            )
    return specs
