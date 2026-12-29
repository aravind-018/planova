"""Hard/soft layout constraint models and deterministic invariant evaluators.

These constraints are intentionally solver-agnostic: the same
``LayoutConstraintSet`` and ``evaluate_floor_layout()`` /
``evaluate_building_layout()`` interfaces can be used by a deterministic
subdivision generator, an OR-Tools CP-SAT optimizer, or a future GNN scorer.

Hard vs. soft semantics:
- ``ConstraintPriority.HARD``: must be satisfied; any violation marks
  ``LayoutEvaluation.is_feasible`` as ``False``.
- ``ConstraintPriority.SOFT``: desirable; violations remain feasible and add a
  non-negative weighted penalty to ``LayoutEvaluation.total_penalty``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import Field, computed_field, field_validator, model_validator
from shapely.geometry import Polygon, box

from planova.layout.geometry import (
    polygon_to_rect,
    rect_to_polygon,
    shared_edge_segment,
)
from planova.layout.models import (
    FloorLayout,
    FloorLayoutSpec,
    PlacedRoom,
    RoomSpec,
    _reject_bool_int,
    _reject_bool_non_finite,
    _require_non_blank,
    expand_requirements_to_room_specs,
)
from planova.schema.building import Wall
from planova.schema.common import Direction, PlanovaModel, Rect
from planova.schema.requirements import Requirements
from planova.validation.geometry import (
    DEFAULT_EPS,
    polygon_covers,
    polygon_to_shapely,
    polygons_overlap,
    segment_touches_polygon_boundary,
    signed_area,
)


class ConstraintPriority(str, Enum):
    """Whether a layout constraint is mandatory or preference-weighted."""

    HARD = "hard"
    SOFT = "soft"


class ConstraintKind(str, Enum):
    """Category of layout constraint or geometric invariant violation."""

    AREA_BOUNDS = "area_bounds"
    DIMENSION_BOUNDS = "dimension_bounds"
    ASPECT_RATIO = "aspect_ratio"
    BOUNDARY_CONTAINMENT = "boundary_containment"
    NO_OVERLAP = "no_overlap"
    ADJACENCY = "adjacency"
    SEPARATION = "separation"
    CONNECTIVITY = "connectivity"
    EXTERIOR_WALL = "exterior_wall"
    FLOOR_ASSIGNMENT = "floor_assignment"
    DIRECTION_PREFERENCE = "direction_preference"
    WALL_ALIGNMENT = "wall_alignment"
    GEOMETRY_VALIDITY = "geometry_validity"


def _require_positive_eps(eps: float) -> float:
    tol = _reject_bool_non_finite(eps, "eps")
    if tol <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps!r}.")
    return tol


def _rect_to_shapely(rect: Rect) -> Polygon:
    return box(rect.min_x, rect.min_y, rect.max_x, rect.max_y)


def _segment_length(seg: tuple[Any, Any]) -> float:
    p1, p2 = seg
    return math.hypot(p2.x - p1.x, p2.y - p1.y)


def _exposed_boundary_length(room_bounds: Rect, boundary: Rect, eps: float) -> float:
    """Return total length of ``room_bounds`` edges collinear with ``boundary``."""
    total = 0.0
    if abs(room_bounds.min_x - boundary.min_x) <= eps:
        total += max(0.0, min(room_bounds.max_y, boundary.max_y) - max(room_bounds.min_y, boundary.min_y))
    if abs(room_bounds.max_x - boundary.max_x) <= eps:
        total += max(0.0, min(room_bounds.max_y, boundary.max_y) - max(room_bounds.min_y, boundary.min_y))
    if abs(room_bounds.min_y - boundary.min_y) <= eps:
        total += max(0.0, min(room_bounds.max_x, boundary.max_x) - max(room_bounds.min_x, boundary.min_x))
    if abs(room_bounds.max_y - boundary.max_y) <= eps:
        total += max(0.0, min(room_bounds.max_x, boundary.max_x) - max(room_bounds.min_x, boundary.min_x))
    return total


def _direction_mismatch_ratio(room_bounds: Rect, boundary: Rect, direction: Direction) -> float:
    """Normalized ``[0, 1]`` penalty measuring how far a room centroid sits from ``direction``."""
    bw = boundary.max_x - boundary.min_x
    bl = boundary.max_y - boundary.min_y
    cx = (room_bounds.min_x + room_bounds.max_x) * 0.5
    cy = (room_bounds.min_y + room_bounds.max_y) * 0.5
    if direction == Direction.NORTH:
        return min(1.0, max(0.0, (boundary.max_y - cy) / bl))
    if direction == Direction.SOUTH:
        return min(1.0, max(0.0, (cy - boundary.min_y) / bl))
    if direction == Direction.EAST:
        return min(1.0, max(0.0, (boundary.max_x - cx) / bw))
    return min(1.0, max(0.0, (cx - boundary.min_x) / bw))


def _room_oriented_dims(room: PlacedRoom) -> tuple[float, float]:
    """Return ``(width_m, length_m)`` in the room's local frame (matching rotation convention)."""
    if room.rotation_deg in (0, 180):
        return room.width_m, room.length_m
    return room.length_m, room.width_m


# --- Constraint models ---


class _PairConstraintBase(PlanovaModel):
    room_a_id: str = Field(min_length=1)
    room_b_id: str = Field(min_length=1)
    priority: ConstraintPriority = ConstraintPriority.SOFT
    weight: float = Field(default=1.0, ge=0)

    @field_validator("room_a_id", "room_b_id")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("weight", mode="before")
    @classmethod
    def _validate_weight(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "weight")

    @model_validator(mode="after")
    def _validate_distinct(self) -> _PairConstraintBase:
        if self.room_a_id == self.room_b_id:
            raise ValueError(f"Constraint must reference two distinct rooms, got {self.room_a_id!r}.")
        return self

    def pair_key(self) -> tuple[str, str]:
        """Return canonical unordered pair key ``(min_id, max_id)``."""
        return (self.room_a_id, self.room_b_id) if self.room_a_id < self.room_b_id else (
            self.room_b_id,
            self.room_a_id,
        )


class AdjacencyConstraint(_PairConstraintBase):
    """Requires or prefers two rooms to share an edge of length >= ``min_shared_edge_m``."""

    min_shared_edge_m: float = Field(default=0.0, ge=0)

    @field_validator("min_shared_edge_m", mode="before")
    @classmethod
    def _validate_min_edge(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "min_shared_edge_m")


class SeparationConstraint(_PairConstraintBase):
    """Requires or prefers two rooms not to touch or to stay at least ``min_distance_m`` apart."""

    min_distance_m: float = Field(default=0.0, ge=0)

    @field_validator("min_distance_m", mode="before")
    @classmethod
    def _validate_min_dist(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "min_distance_m")


class FloorRestrictionConstraint(PlanovaModel):
    """Restricts or prefers a room to be placed on one of ``allowed_levels``."""

    room_id: str = Field(min_length=1)
    allowed_levels: tuple[int, ...] = Field(min_length=1)
    priority: ConstraintPriority = ConstraintPriority.HARD
    weight: float = Field(default=1.0, ge=0)

    @field_validator("room_id")
    @classmethod
    def _validate_room_id(cls, value: str) -> str:
        return _require_non_blank(value, "room_id")

    @field_validator("weight", mode="before")
    @classmethod
    def _validate_weight(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "weight")

    @field_validator("allowed_levels", mode="before")
    @classmethod
    def _validate_levels(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)):
            raise ValueError("allowed_levels must be a sequence of non-negative integers.")
        items = list(value)
        if not items:
            raise ValueError("allowed_levels must not be empty.")
        normalized: list[int] = []
        for item in items:
            lvl = _reject_bool_int(item, "allowed_levels item")
            if lvl < 0:
                raise ValueError(f"Floor level must be >= 0, got {lvl!r}.")
            normalized.append(lvl)
        return tuple(sorted(set(normalized)))


class DirectionPreferenceConstraint(PlanovaModel):
    """Prefers or requires a room to sit toward a cardinal side of the floor boundary."""

    room_id: str = Field(min_length=1)
    direction: Direction
    priority: ConstraintPriority = ConstraintPriority.SOFT
    weight: float = Field(default=1.0, ge=0)

    @field_validator("room_id")
    @classmethod
    def _validate_room_id(cls, value: str) -> str:
        return _require_non_blank(value, "room_id")

    @field_validator("weight", mode="before")
    @classmethod
    def _validate_weight(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "weight")


class ExteriorWallConstraint(PlanovaModel):
    """Requires or prefers a room to touch the buildable boundary."""

    room_id: str = Field(min_length=1)
    min_exposed_length_m: float = Field(default=0.0, ge=0)
    priority: ConstraintPriority = ConstraintPriority.SOFT
    weight: float = Field(default=1.0, ge=0)

    @field_validator("room_id")
    @classmethod
    def _validate_room_id(cls, value: str) -> str:
        return _require_non_blank(value, "room_id")

    @field_validator("min_exposed_length_m", "weight", mode="before")
    @classmethod
    def _validate_numeric(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)


class ConnectivityConstraint(PlanovaModel):
    """Requires or prefers placed rooms on a floor to form a shared-edge connected graph."""

    root_room_id: str | None = None
    min_shared_edge_m: float = Field(default=0.0, ge=0)
    priority: ConstraintPriority = ConstraintPriority.HARD
    weight: float = Field(default=1.0, ge=0)

    @field_validator("root_room_id")
    @classmethod
    def _validate_root_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, "root_room_id")

    @field_validator("min_shared_edge_m", "weight", mode="before")
    @classmethod
    def _validate_numeric(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)


class LayoutConstraintSet(PlanovaModel):
    """Complete solver-agnostic specification of rooms and layout constraints."""

    boundary: Rect
    floor_specs: list[FloorLayoutSpec] = Field(default_factory=list)
    room_specs: list[RoomSpec] = Field(default_factory=list)
    require_containment: bool = True
    require_no_overlap: bool = True
    adjacencies: list[AdjacencyConstraint] = Field(default_factory=list)
    separations: list[SeparationConstraint] = Field(default_factory=list)
    floor_restrictions: list[FloorRestrictionConstraint] = Field(default_factory=list)
    direction_preferences: list[DirectionPreferenceConstraint] = Field(default_factory=list)
    exterior_walls: list[ExteriorWallConstraint] = Field(default_factory=list)
    connectivity: ConnectivityConstraint | None = None

    @model_validator(mode="after")
    def _validate_references_and_conflicts(self) -> LayoutConstraintSet:
        seen_rooms: set[str] = set()
        for spec in self.room_specs:
            if spec.id in seen_rooms:
                raise ValueError(f"Duplicate RoomSpec ID {spec.id!r}.")
            seen_rooms.add(spec.id)

        seen_levels: set[int] = set()
        seen_floor_ids: set[str] = set()
        for fspec in self.floor_specs:
            if fspec.level in seen_levels:
                raise ValueError(f"Duplicate FloorLayoutSpec level {fspec.level}.")
            seen_levels.add(fspec.level)
            if fspec.floor_id is not None:
                if fspec.floor_id in seen_floor_ids:
                    raise ValueError(f"Duplicate FloorLayoutSpec floor_id {fspec.floor_id!r}.")
                seen_floor_ids.add(fspec.floor_id)

        def _require_room(room_id: str, label: str) -> None:
            if room_id not in seen_rooms:
                raise ValueError(f"{label} references unknown room ID {room_id!r}.")

        hard_adj: set[tuple[str, str]] = set()
        for adj in self.adjacencies:
            _require_room(adj.room_a_id, "AdjacencyConstraint")
            _require_room(adj.room_b_id, "AdjacencyConstraint")
            if adj.priority == ConstraintPriority.HARD:
                hard_adj.add(adj.pair_key())

        for sep in self.separations:
            _require_room(sep.room_a_id, "SeparationConstraint")
            _require_room(sep.room_b_id, "SeparationConstraint")
            if sep.priority == ConstraintPriority.HARD and sep.pair_key() in hard_adj:
                raise ValueError(
                    f"Contradictory HARD adjacency and separation constraints for rooms "
                    f"{sep.pair_key()}."
                )

        for fr in self.floor_restrictions:
            _require_room(fr.room_id, "FloorRestrictionConstraint")
        for dp in self.direction_preferences:
            _require_room(dp.room_id, "DirectionPreferenceConstraint")
        for ew in self.exterior_walls:
            _require_room(ew.room_id, "ExteriorWallConstraint")
        if self.connectivity is not None and self.connectivity.root_room_id is not None:
            _require_room(self.connectivity.root_room_id, "ConnectivityConstraint")

        return self

    def spec_by_id(self, room_id: str) -> RoomSpec | None:
        """Return the ``RoomSpec`` matching ``room_id``, or ``None``."""
        return next((spec for spec in self.room_specs if spec.id == room_id), None)


# --- Evaluation models ---


class ConstraintViolation(PlanovaModel):
    """Single hard or soft constraint violation."""

    kind: ConstraintKind
    priority: ConstraintPriority
    message: str
    room_ids: tuple[str, ...] = ()
    penalty: float = Field(default=0.0, ge=0)
    floor_level: int | None = None


class LayoutEvaluation(PlanovaModel):
    """Aggregated feasibility and penalty result for a candidate layout."""

    violations: list[ConstraintViolation] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hard_violations(self) -> list[ConstraintViolation]:
        """Return only HARD-priority violations."""
        return [v for v in self.violations if v.priority == ConstraintPriority.HARD]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def soft_violations(self) -> list[ConstraintViolation]:
        """Return only SOFT-priority violations."""
        return [v for v in self.violations if v.priority == ConstraintPriority.SOFT]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_feasible(self) -> bool:
        """Return True when zero HARD violations are present."""
        return all(v.priority != ConstraintPriority.HARD for v in self.violations)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_penalty(self) -> float:
        """Sum of penalties across all SOFT violations."""
        return math.fsum(
            v.penalty for v in self.violations if v.priority == ConstraintPriority.SOFT
        )


# --- Invariant & constraint evaluation functions ---


def check_layout_invariants(
    floor_layout: FloorLayout,
    *,
    walls: Sequence[Wall] = (),
    require_containment: bool = True,
    require_no_overlap: bool = True,
    eps: float = DEFAULT_EPS,
) -> list[ConstraintViolation]:
    """Check geometric invariants on a single ``FloorLayout``.

    Reuses ``planova.layout.geometry`` and ``planova.validation.geometry``.
    Does not mutate inputs.
    """
    tol = _require_positive_eps(eps)
    violations: list[ConstraintViolation] = []
    boundary_poly = _rect_to_shapely(floor_layout.boundary)
    seen_ids: set[str] = set()
    valid_polys: list[tuple[PlacedRoom, Polygon]] = []

    for room in floor_layout.rooms:
        if room.spec_id in seen_ids:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.GEOMETRY_VALIDITY,
                    priority=ConstraintPriority.HARD,
                    message=f"Duplicate room ID {room.spec_id!r} on floor level {floor_layout.level}.",
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )
        else:
            seen_ids.add(room.spec_id)

        if room.floor_level != floor_layout.level:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.FLOOR_ASSIGNMENT,
                    priority=ConstraintPriority.HARD,
                    message=(
                        f"Room {room.spec_id!r} has floor_level={room.floor_level}, "
                        f"expected {floor_layout.level}."
                    ),
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )
        if floor_layout.floor_id is not None and room.floor_id is not None:
            if room.floor_id != floor_layout.floor_id:
                violations.append(
                    ConstraintViolation(
                        kind=ConstraintKind.FLOOR_ASSIGNMENT,
                        priority=ConstraintPriority.HARD,
                        message=(
                            f"Room {room.spec_id!r} has floor_id={room.floor_id!r}, "
                            f"expected {floor_layout.floor_id!r}."
                        ),
                        room_ids=(room.spec_id,),
                        floor_level=floor_layout.level,
                    )
                )

        poly_pts = rect_to_polygon(room.bounds)
        try:
            polygon_to_rect(poly_pts)
            poly = polygon_to_shapely(poly_pts)
        except ValueError as exc:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.GEOMETRY_VALIDITY,
                    priority=ConstraintPriority.HARD,
                    message=f"Room {room.spec_id!r} has invalid polygon geometry: {exc}",
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )
            continue

        if not poly.is_valid or signed_area(poly_pts) <= tol or poly.area <= tol:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.GEOMETRY_VALIDITY,
                    priority=ConstraintPriority.HARD,
                    message=f"Room {room.spec_id!r} polygon is degenerate or invalid.",
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )
            continue

        if room.width_m <= tol or room.length_m <= tol:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.DIMENSION_BOUNDS,
                    priority=ConstraintPriority.HARD,
                    message=f"Room {room.spec_id!r} dimensions must exceed eps.",
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )

        if require_containment and not polygon_covers(boundary_poly, poly, eps=tol):
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.BOUNDARY_CONTAINMENT,
                    priority=ConstraintPriority.HARD,
                    message=(
                        f"Room {room.spec_id!r} lies outside floor level {floor_layout.level} "
                        f"boundary."
                    ),
                    room_ids=(room.spec_id,),
                    floor_level=floor_layout.level,
                )
            )

        valid_polys.append((room, poly))

    if require_no_overlap:
        for i in range(len(valid_polys)):
            room_a, poly_a = valid_polys[i]
            for j in range(i + 1, len(valid_polys)):
                room_b, poly_b = valid_polys[j]
                if polygons_overlap(poly_a, poly_b, eps=tol):
                    overlap_area = poly_a.intersection(poly_b).area
                    violations.append(
                        ConstraintViolation(
                            kind=ConstraintKind.NO_OVERLAP,
                            priority=ConstraintPriority.HARD,
                            message=(
                                f"Rooms {room_a.spec_id!r} and {room_b.spec_id!r} overlap "
                                f"by {overlap_area:.4f} m2."
                            ),
                            room_ids=(room_a.spec_id, room_b.spec_id),
                            floor_level=floor_layout.level,
                        )
                    )

    if walls:
        room_map = {r.spec_id: r for r in floor_layout.rooms}
        for room in floor_layout.rooms:
            poly_pts = rect_to_polygon(room.bounds)
            expected_walls = {
                w.id
                for w in walls
                if segment_touches_polygon_boundary(w.start, w.end, poly_pts, eps=tol)
            }
            actual_walls = set(room.wall_ids)
            if actual_walls != expected_walls:
                violations.append(
                    ConstraintViolation(
                        kind=ConstraintKind.WALL_ALIGNMENT,
                        priority=ConstraintPriority.HARD,
                        message=(
                            f"Room {room.spec_id!r} wall_ids {sorted(actual_walls)} do not match "
                            f"touching walls {sorted(expected_walls)}."
                        ),
                        room_ids=(room.spec_id,),
                        floor_level=floor_layout.level,
                    )
                )
        for wall in walls:
            expected_rooms = {
                r.spec_id
                for r in floor_layout.rooms
                if segment_touches_polygon_boundary(
                    wall.start, wall.end, rect_to_polygon(r.bounds), eps=tol
                )
            }
            actual_rooms = {rid for rid in wall.room_ids if rid in room_map}
            unknown_rooms = set(wall.room_ids) - set(room_map)
            if unknown_rooms or actual_rooms != expected_rooms:
                violations.append(
                    ConstraintViolation(
                        kind=ConstraintKind.WALL_ALIGNMENT,
                        priority=ConstraintPriority.HARD,
                        message=(
                            f"Wall {wall.id!r} room_ids {sorted(wall.room_ids)} do not match "
                            f"touching rooms {sorted(expected_rooms)}."
                        ),
                        room_ids=tuple(sorted(expected_rooms | actual_rooms)),
                        floor_level=floor_layout.level,
                    )
                )

    return violations


def _check_spec_bounds(
    room: PlacedRoom,
    spec: RoomSpec,
    floor_level: int,
    tol: float,
) -> list[ConstraintViolation]:
    issues: list[ConstraintViolation] = []
    area = room.area_m2
    if area < spec.area.min_m2 - tol:
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.AREA_BOUNDS,
                priority=ConstraintPriority.HARD,
                message=(
                    f"Room {room.spec_id!r} area ({area:.3f} m2) is below "
                    f"minimum ({spec.area.min_m2:.3f} m2)."
                ),
                room_ids=(room.spec_id,),
                floor_level=floor_level,
            )
        )
    if spec.area.max_m2 is not None and area > spec.area.max_m2 + tol:
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.AREA_BOUNDS,
                priority=ConstraintPriority.HARD,
                message=(
                    f"Room {room.spec_id!r} area ({area:.3f} m2) exceeds "
                    f"maximum ({spec.area.max_m2:.3f} m2)."
                ),
                room_ids=(room.spec_id,),
                floor_level=floor_level,
            )
        )

    eff_w, eff_l = _room_oriented_dims(room)
    if eff_w < spec.width.min_m - tol or (
        spec.width.max_m is not None and eff_w > spec.width.max_m + tol
    ):
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.DIMENSION_BOUNDS,
                priority=ConstraintPriority.HARD,
                message=(
                    f"Room {room.spec_id!r} width ({eff_w:.3f} m) is outside "
                    f"[{spec.width.min_m}, {spec.width.max_m}]."
                ),
                room_ids=(room.spec_id,),
                floor_level=floor_level,
            )
        )
    if eff_l < spec.length.min_m - tol or (
        spec.length.max_m is not None and eff_l > spec.length.max_m + tol
    ):
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.DIMENSION_BOUNDS,
                priority=ConstraintPriority.HARD,
                message=(
                    f"Room {room.spec_id!r} length ({eff_l:.3f} m) is outside "
                    f"[{spec.length.min_m}, {spec.length.max_m}]."
                ),
                room_ids=(room.spec_id,),
                floor_level=floor_level,
            )
        )

    if spec.max_aspect_ratio is not None and room.aspect_ratio > spec.max_aspect_ratio + tol:
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.ASPECT_RATIO,
                priority=ConstraintPriority.HARD,
                message=(
                    f"Room {room.spec_id!r} aspect ratio ({room.aspect_ratio:.3f}) exceeds "
                    f"max_aspect_ratio ({spec.max_aspect_ratio:.3f})."
                ),
                room_ids=(room.spec_id,),
                floor_level=floor_level,
            )
        )

    if spec.floor_level is not None and room.floor_level != spec.floor_level:
        priority = ConstraintPriority.HARD if spec.floor_locked else ConstraintPriority.SOFT
        penalty = 0.0 if priority == ConstraintPriority.HARD else 1.0
        issues.append(
            ConstraintViolation(
                kind=ConstraintKind.FLOOR_ASSIGNMENT,
                priority=priority,
                message=(
                    f"Room {room.spec_id!r} is on floor {room.floor_level}, "
                    f"expected {spec.floor_level}."
                ),
                room_ids=(room.spec_id,),
                penalty=penalty,
                floor_level=floor_level,
            )
        )
    return issues


def _record_violation(
    violations: list[ConstraintViolation],
    kind: ConstraintKind,
    priority: ConstraintPriority,
    message: str,
    room_ids: tuple[str, ...],
    weight: float,
    ratio: float,
    floor_level: int,
) -> None:
    penalty = 0.0 if priority == ConstraintPriority.HARD else max(0.0, weight * ratio)
    violations.append(
        ConstraintViolation(
            kind=kind,
            priority=priority,
            message=message,
            room_ids=room_ids,
            penalty=penalty,
            floor_level=floor_level,
        )
    )


def evaluate_floor_layout(
    floor_layout: FloorLayout,
    constraint_set: LayoutConstraintSet,
    *,
    walls: Sequence[Wall] = (),
    eps: float = DEFAULT_EPS,
) -> LayoutEvaluation:
    """Evaluate geometric invariants and hard/soft constraints on one ``FloorLayout``."""
    tol = _require_positive_eps(eps)
    violations = check_layout_invariants(
        floor_layout,
        walls=walls,
        require_containment=constraint_set.require_containment,
        require_no_overlap=constraint_set.require_no_overlap,
        eps=tol,
    )

    room_map: dict[str, PlacedRoom] = {r.spec_id: r for r in floor_layout.rooms}
    spec_map: dict[str, RoomSpec] = {s.id: s for s in constraint_set.room_specs}

    for room in floor_layout.rooms:
        spec = spec_map.get(room.spec_id)
        if spec is None:
            continue
        violations.extend(_check_spec_bounds(room, spec, floor_layout.level, tol))

    # Adjacency constraints (both rooms on this floor).
    for adj in constraint_set.adjacencies:
        ra = room_map.get(adj.room_a_id)
        rb = room_map.get(adj.room_b_id)
        if ra is None or rb is None:
            continue
        seg = shared_edge_segment(ra.bounds, rb.bounds, eps=tol)
        shared_len = _segment_length(seg) if seg is not None else 0.0
        required_len = max(adj.min_shared_edge_m, tol)
        if seg is None or shared_len < required_len - tol:
            _record_violation(
                violations,
                ConstraintKind.ADJACENCY,
                adj.priority,
                (
                    f"Rooms {ra.spec_id!r} and {rb.spec_id!r} share edge length "
                    f"{shared_len:.3f} m (< required {adj.min_shared_edge_m:.3f} m)."
                ),
                (ra.spec_id, rb.spec_id),
                adj.weight,
                1.0,
                floor_layout.level,
            )

    # Separation constraints (both rooms on this floor).
    for sep in constraint_set.separations:
        ra = room_map.get(sep.room_a_id)
        rb = room_map.get(sep.room_b_id)
        if ra is None or rb is None:
            continue
        poly_a = _rect_to_shapely(ra.bounds)
        poly_b = _rect_to_shapely(rb.bounds)
        seg = shared_edge_segment(ra.bounds, rb.bounds, eps=tol)
        overlapping = polygons_overlap(poly_a, poly_b, eps=tol)
        dist = 0.0 if overlapping else float(poly_a.distance(poly_b))
        violated = overlapping or (sep.min_distance_m <= tol and seg is not None) or (
            sep.min_distance_m > tol and dist < sep.min_distance_m - tol
        )
        if violated:
            ratio = (
                1.0
                if sep.min_distance_m <= tol
                else min(1.0, max(0.0, (sep.min_distance_m - dist) / sep.min_distance_m))
            )
            _record_violation(
                violations,
                ConstraintKind.SEPARATION,
                sep.priority,
                (
                    f"Rooms {ra.spec_id!r} and {rb.spec_id!r} violate separation "
                    f"(distance={dist:.3f} m, min_distance_m={sep.min_distance_m:.3f} m)."
                ),
                (ra.spec_id, rb.spec_id),
                sep.weight,
                ratio,
                floor_layout.level,
            )

    # Floor restriction constraints.
    for fr in constraint_set.floor_restrictions:
        room = room_map.get(fr.room_id)
        if room is not None and room.floor_level not in fr.allowed_levels:
            _record_violation(
                violations,
                ConstraintKind.FLOOR_ASSIGNMENT,
                fr.priority,
                (
                    f"Room {room.spec_id!r} on floor {room.floor_level} is not in "
                    f"allowed_levels {list(fr.allowed_levels)}."
                ),
                (room.spec_id,),
                fr.weight,
                1.0,
                floor_layout.level,
            )

    # Direction preferences.
    for dp in constraint_set.direction_preferences:
        room = room_map.get(dp.room_id)
        if room is None:
            continue
        ratio = _direction_mismatch_ratio(room.bounds, floor_layout.boundary, dp.direction)
        if ratio > 0.5 + tol:
            _record_violation(
                violations,
                ConstraintKind.DIRECTION_PREFERENCE,
                dp.priority,
                (
                    f"Room {room.spec_id!r} centroid is away from preferred direction "
                    f"{dp.direction.value!r}."
                ),
                (room.spec_id,),
                dp.weight,
                ratio,
                floor_layout.level,
            )

    # Exterior wall constraints.
    for ew in constraint_set.exterior_walls:
        room = room_map.get(ew.room_id)
        if room is None:
            continue
        exposed = _exposed_boundary_length(room.bounds, floor_layout.boundary, tol)
        required = max(ew.min_exposed_length_m, tol)
        if exposed < required - tol:
            ratio = 1.0 if ew.min_exposed_length_m <= tol else min(
                1.0, max(0.0, (ew.min_exposed_length_m - exposed) / ew.min_exposed_length_m)
            )
            _record_violation(
                violations,
                ConstraintKind.EXTERIOR_WALL,
                ew.priority,
                (
                    f"Room {room.spec_id!r} exterior exposure ({exposed:.3f} m) is below "
                    f"required ({ew.min_exposed_length_m:.3f} m)."
                ),
                (room.spec_id,),
                ew.weight,
                ratio,
                floor_layout.level,
            )

    # Floor connectivity constraint (shared-edge adjacency graph).
    if constraint_set.connectivity is not None and floor_layout.rooms:
        conn = constraint_set.connectivity
        min_edge = max(conn.min_shared_edge_m, tol)
        adjacency: dict[str, set[str]] = {r.spec_id: set() for r in floor_layout.rooms}
        rooms_list = floor_layout.rooms
        for i in range(len(rooms_list)):
            ra = rooms_list[i]
            for j in range(i + 1, len(rooms_list)):
                rb = rooms_list[j]
                seg = shared_edge_segment(ra.bounds, rb.bounds, eps=tol)
                if seg is not None and _segment_length(seg) >= min_edge - tol:
                    adjacency[ra.spec_id].add(rb.spec_id)
                    adjacency[rb.spec_id].add(ra.spec_id)

        root = (
            conn.root_room_id
            if conn.root_room_id is not None and conn.root_room_id in adjacency
            else min(adjacency)
        )
        visited: set[str] = {root}
        queue: deque[str] = deque([root])
        while queue:
            curr = queue.popleft()
            for nbr in sorted(adjacency[curr]):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        disconnected = sorted(set(adjacency) - visited)
        if disconnected:
            ratio = len(disconnected) / len(adjacency)
            _record_violation(
                violations,
                ConstraintKind.CONNECTIVITY,
                conn.priority,
                f"Disconnected rooms on floor {floor_layout.level}: {disconnected}.",
                tuple(disconnected),
                conn.weight,
                ratio,
                floor_layout.level,
            )

    return LayoutEvaluation(violations=violations)


def evaluate_building_layout(
    floor_layouts: Sequence[FloorLayout],
    constraint_set: LayoutConstraintSet,
    *,
    walls_by_level: Mapping[int, Sequence[Wall]] | None = None,
    eps: float = DEFAULT_EPS,
) -> LayoutEvaluation:
    """Evaluate invariants and constraints across multiple ``FloorLayout`` levels."""
    tol = _require_positive_eps(eps)
    violations: list[ConstraintViolation] = []
    seen_levels: set[int] = set()
    seen_rooms: dict[str, int] = {}

    for fl in floor_layouts:
        if fl.level in seen_levels:
            violations.append(
                ConstraintViolation(
                    kind=ConstraintKind.FLOOR_ASSIGNMENT,
                    priority=ConstraintPriority.HARD,
                    message=f"Duplicate FloorLayout for level {fl.level}.",
                    floor_level=fl.level,
                )
            )
        seen_levels.add(fl.level)

        walls = walls_by_level.get(fl.level, ()) if walls_by_level is not None else ()
        fl_eval = evaluate_floor_layout(fl, constraint_set, walls=walls, eps=tol)
        violations.extend(fl_eval.violations)

        for room in fl.rooms:
            if room.spec_id in seen_rooms and seen_rooms[room.spec_id] != fl.level:
                violations.append(
                    ConstraintViolation(
                        kind=ConstraintKind.GEOMETRY_VALIDITY,
                        priority=ConstraintPriority.HARD,
                        message=(
                            f"Room ID {room.spec_id!r} appears on multiple floors "
                            f"({seen_rooms[room.spec_id]} and {fl.level})."
                        ),
                        room_ids=(room.spec_id,),
                        floor_level=fl.level,
                    )
                )
            seen_rooms[room.spec_id] = fl.level

    return LayoutEvaluation(violations=violations)


def build_constraints_from_requirements(
    requirements: Requirements,
    boundary: Rect,
    *,
    id_prefix: str = "room",
    start_index: int = 1,
) -> tuple[list[RoomSpec], LayoutConstraintSet]:
    """Build ``RoomSpec`` objects and a ``LayoutConstraintSet`` from ``Requirements``."""
    specs = expand_requirements_to_room_specs(
        requirements,
        id_prefix=id_prefix,
        start_index=start_index,
    )
    specs_by_type: dict[Any, list[RoomSpec]] = {}
    for spec in specs:
        specs_by_type.setdefault(spec.room_type, []).append(spec)

    adjacencies: list[AdjacencyConstraint] = []
    for pref in requirements.adjacency_preferences:
        priority = ConstraintPriority.HARD if pref.required else ConstraintPriority.SOFT
        rooms_a = specs_by_type.get(pref.room_a, [])
        rooms_b = specs_by_type.get(pref.room_b, [])
        for ra in rooms_a:
            for rb in rooms_b:
                if ra.id != rb.id:
                    adjacencies.append(
                        AdjacencyConstraint(
                            room_a_id=ra.id,
                            room_b_id=rb.id,
                            priority=priority,
                            weight=1.0,
                        )
                    )

    floor_restrictions: list[FloorRestrictionConstraint] = []
    direction_preferences: list[DirectionPreferenceConstraint] = []
    exterior_walls: list[ExteriorWallConstraint] = []
    for spec in specs:
        if spec.floor_level is not None and spec.floor_locked:
            floor_restrictions.append(
                FloorRestrictionConstraint(
                    room_id=spec.id,
                    allowed_levels=(spec.floor_level,),
                    priority=ConstraintPriority.HARD,
                )
            )
        if spec.preferred_direction is not None:
            direction_preferences.append(
                DirectionPreferenceConstraint(
                    room_id=spec.id,
                    direction=spec.preferred_direction,
                    priority=ConstraintPriority.SOFT,
                )
            )
        if spec.requires_exterior_wall:
            exterior_walls.append(
                ExteriorWallConstraint(
                    room_id=spec.id,
                    priority=ConstraintPriority.SOFT,
                )
            )

    floor_specs = [
        FloorLayoutSpec(level=lvl, elevation_m=lvl * 3.0, height_m=3.0, boundary=boundary)
        for lvl in range(requirements.floors)
    ]

    constraint_set = LayoutConstraintSet(
        boundary=boundary,
        floor_specs=floor_specs,
        room_specs=specs,
        adjacencies=adjacencies,
        floor_restrictions=floor_restrictions,
        direction_preferences=direction_preferences,
        exterior_walls=exterior_walls,
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    return specs, constraint_set
