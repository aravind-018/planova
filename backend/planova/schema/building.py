"""Pydantic schema and geometric invariants for the Planova Building model."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, computed_field, field_validator, model_validator

from planova.schema.common import (
    EPS,
    HEX_COLOUR_RE,
    SCHEMA_VERSION,
    DoorSwing,
    LightType,
    MaterialKind,
    PlanovaModel,
    Point2D,
    Rect,
    RoofType,
    RoomType,
    RotationDeg,
    Setbacks,
    Size3D,
    StairShape,
    WallKind,
)
from planova.validation.geometry import (
    is_axis_aligned_segment,
    polygon_to_shapely,
    signed_area,
)
from planova.validation.invariants import run_building_invariants


def _validate_hex_colour(value: str) -> str:
    """Ensure colour strings use #RRGGBB hex format."""
    if not HEX_COLOUR_RE.match(value):
        raise ValueError(f"Colour must be a 6-digit hex string (#RRGGBB), got {value!r}.")
    return value


class Material(PlanovaModel):
    """Surface material definition used by architectural elements."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: MaterialKind
    colour: str
    texture: str | None = None

    @field_validator("colour")
    @classmethod
    def _check_colour(cls, value: str) -> str:
        return _validate_hex_colour(value)


class Light(PlanovaModel):
    """Interior lighting fixture inside a room."""

    id: str = Field(min_length=1)
    type: LightType
    position: Point2D
    intensity: float = Field(gt=0)
    colour: str = "#FFFFFF"

    @field_validator("colour")
    @classmethod
    def _check_colour(cls, value: str) -> str:
        return _validate_hex_colour(value)


class Furniture(PlanovaModel):
    """Placed furniture item inside a room."""

    id: str = Field(min_length=1)
    catalog_id: str = Field(min_length=1)
    room_id: str = Field(min_length=1)
    position: Point2D
    elevation_m: float = Field(default=0.0, ge=0)
    rotation_deg: RotationDeg = 0
    size_m: Size3D
    material_overrides: dict[str, str] | None = None


class Door(PlanovaModel):
    """Door opening hosted on a wall segment."""

    id: str = Field(min_length=1)
    wall_id: str = Field(min_length=1)
    offset_m: float = Field(ge=0)
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    swing: DoorSwing
    opens_into_room_id: str | None = None


class Window(PlanovaModel):
    """Window opening hosted on a wall segment."""

    id: str = Field(min_length=1)
    wall_id: str = Field(min_length=1)
    offset_m: float = Field(ge=0)
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    sill_height_m: float = Field(ge=0)


class Wall(PlanovaModel):
    """Axis-aligned wall segment with positive length and thickness."""

    id: str = Field(min_length=1)
    start: Point2D
    end: Point2D
    thickness_m: float = Field(gt=0)
    kind: WallKind
    room_ids: list[str] = Field(default_factory=list)
    opening_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_axis_aligned(self) -> Wall:
        if not is_axis_aligned_segment(self.start, self.end):
            dx = abs(self.end.x - self.start.x)
            dy = abs(self.end.y - self.start.y)
            if dx <= EPS and dy <= EPS:
                raise ValueError(f"Wall {self.id!r} must have positive length.")
            raise ValueError(f"Wall {self.id!r} must be axis-aligned.")
        return self


class Stair(PlanovaModel):
    """Staircase connecting two floors via one staircase room on each floor."""

    id: str = Field(min_length=1)
    shape: StairShape
    position: Point2D
    rotation_deg: RotationDeg = 0
    width_m: float = Field(gt=0)
    run_m: float = Field(gt=0)
    from_floor_id: str = Field(min_length=1)
    to_floor_id: str = Field(min_length=1)
    stair_room_ids: list[str] = Field(min_length=2, max_length=2)
    rise_m: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_distinct_endpoints(self) -> Stair:
        if self.from_floor_id == self.to_floor_id:
            raise ValueError(f"Stair {self.id!r} must connect two distinct floors.")
        if self.stair_room_ids[0] == self.stair_room_ids[1]:
            raise ValueError(f"Stair {self.id!r} must reference two distinct staircase rooms.")
        return self


class Room(PlanovaModel):
    """Enclosed rectangular room on a floor with derived area."""

    id: str = Field(min_length=1)
    type: RoomType
    name: str = Field(min_length=1)
    polygon: list[Point2D]
    wall_ids: list[str] = Field(default_factory=list)
    floor_material_id: str | None = None
    wall_material_id: str | None = None
    ceiling_material_id: str | None = None
    furniture: list[Furniture] = Field(default_factory=list)
    lights: list[Light] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "area_m2" in data:
            return {k: v for k, v in data.items() if k != "area_m2"}
        return data

    @model_validator(mode="after")
    def _validate_ccw_rectangle(self) -> Room:
        if len(self.polygon) != 4:
            raise ValueError(f"Room {self.id!r} polygon must have exactly 4 corners.")
        if signed_area(self.polygon) <= EPS:
            raise ValueError(f"Room {self.id!r} polygon must be counter-clockwise with positive area.")
        for i in range(4):
            a = self.polygon[i]
            b = self.polygon[(i + 1) % 4]
            if not is_axis_aligned_segment(a, b):
                raise ValueError(f"Room {self.id!r} polygon must be an axis-aligned rectangle.")
        poly = polygon_to_shapely(self.polygon)
        min_x, min_y, max_x, max_y = poly.bounds
        if abs(poly.area - (max_x - min_x) * (max_y - min_y)) > EPS:
            raise ValueError(f"Room {self.id!r} polygon must form a valid rectangle.")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def area_m2(self) -> float:
        """Derived floor area in square metres computed from the polygon."""
        return round(polygon_to_shapely(self.polygon).area, 6)


class Floor(PlanovaModel):
    """Single building storey ordered upward from level 0."""

    id: str = Field(min_length=1)
    level: int = Field(ge=0)
    elevation_m: float = Field(ge=0)
    height_m: float = Field(gt=0)
    rooms: list[Room] = Field(default_factory=list)
    walls: list[Wall] = Field(default_factory=list)
    doors: list[Door] = Field(default_factory=list)
    windows: list[Window] = Field(default_factory=list)
    stairs: list[Stair] = Field(default_factory=list)


class Roof(PlanovaModel):
    """Roof specification covering the building."""

    type: RoofType
    pitch_deg: float = Field(default=0.0, ge=0, lt=90)
    overhang_m: float = Field(default=0.0, ge=0)
    material_id: str = Field(min_length=1)


class Plot(PlanovaModel):
    """Rectangular land plot with setbacks and derived buildable area."""

    width_m: float = Field(gt=0)
    length_m: float = Field(gt=0)
    setbacks_m: Setbacks = Field(default_factory=Setbacks)

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "buildable_area" in data:
            return {k: v for k, v in data.items() if k != "buildable_area"}
        return data

    @model_validator(mode="after")
    def _validate_buildable_extent(self) -> Plot:
        min_x = self.setbacks_m.left
        max_x = self.width_m - self.setbacks_m.right
        min_y = self.setbacks_m.front
        max_y = self.length_m - self.setbacks_m.back
        if max_x <= min_x + EPS or max_y <= min_y + EPS:
            raise ValueError("Plot setbacks leave no positive buildable area.")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def buildable_area(self) -> Rect:
        """Derived buildable rectangle after subtracting plot setbacks."""
        return Rect(
            min_x=round(self.setbacks_m.left, 6),
            min_y=round(self.setbacks_m.front, 6),
            max_x=round(self.width_m - self.setbacks_m.right, 6),
            max_y=round(self.length_m - self.setbacks_m.back, 6),
        )


class Building(PlanovaModel):
    """Single source of truth for a Planova residential building design."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    schema_version: str = SCHEMA_VERSION
    units: Literal["metres"] = "metres"
    plot: Plot
    floors: list[Floor] = Field(min_length=1)
    roof: Roof | None = None
    materials: list[Material] = Field(default_factory=list)
    style: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_building(self) -> Building:
        issues = run_building_invariants(self, fail_fast=True)
        if issues:
            raise ValueError(issues[0].message)
        return self
