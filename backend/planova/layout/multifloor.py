"""Deterministic multi-floor layout orchestration and staircase alignment.

Coordinates existing Planova components into a single reproducible pipeline:
1. Validate building-level inputs, floor order, elevations, IDs, and stair specs.
2. Compute aligned staircase core regions across connected floor chains
   (preserving exact room placements when ``existing_layout`` is supplied).
3. Generate per-floor room layouts via ``place_single_floor_rooms()`` without
   relaxing hard constraints.
4. Place and validate staircases via ``place_stair_between_floors()`` and
   ``validate_stair_placement()`` (one ``Stair`` stored on ``from_floor.stairs``).
5. Extract atomic walls via ``extract_atomic_walls()`` and synchronize references.
6. Place entrance door, BFS-spanning interior doors, and optional exterior windows
   via ``planova.layout.openings``.
7. Assemble the Pydantic ``Building`` model and verify it with ``validate_building()``.

Schema & limitation notes:
- Reuses frozen ``planova.schema`` models verbatim.
- ``StairShape.L_SHAPED`` uses its rectangular bounding envelope only; U-shaped
  stairs remain unsupported and are rejected.
- No regulatory code rules or ML/GNN components are introduced.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import Field, field_validator, model_validator
from shapely.geometry import Polygon
from shapely.ops import unary_union

from planova.layout.constraints import (
    ConnectivityConstraint,
    ConstraintPriority,
    LayoutConstraintSet,
    evaluate_floor_layout,
)
from planova.layout.geometry import DEFAULT_GRID_M, rect_dimensions
from planova.layout.models import (
    FloorLayout,
    FloorLayoutSpec,
    PlacedRoom,
    RoomSpec,
    _reject_bool_int,
    _reject_bool_non_finite,
    _require_non_blank,
)
from planova.layout.openings import (
    DEFAULT_EDGE_MARGIN_M,
    attach_opening_to_wall,
    place_door_on_wall,
    place_window_on_wall,
)
from planova.layout.placement import DEFAULT_MAX_CANDIDATES, place_single_floor_rooms
from planova.layout.stairs import (
    DEFAULT_STAIR_MARGIN_M,
    attach_stair_to_floor,
    place_stair_between_floors,
    validate_stair_placement,
)
from planova.layout.walls import WallTopologyError, extract_atomic_walls
from planova.schema.building import Building, Door, Floor, Plot, Room, Stair, Wall, Window
from planova.schema.common import (
    DOOR_CLEARANCE_M,
    DoorSwing,
    PlanovaModel,
    Rect,
    RoomType,
    RotationDeg,
    StairShape,
)
from planova.validation.geometry import (
    DEFAULT_EPS,
    door_clearance_rect,
    polygon_covers,
    polygon_to_shapely,
    polygons_overlap,
    stair_footprint,
    wall_length,
)
from planova.validation.models import ValidationReport
from planova.validation.rules import validate_building

_DAYLIGHT_ROOM_TYPES: frozenset[RoomType] = frozenset(
    {
        RoomType.LIVING,
        RoomType.BEDROOM,
        RoomType.KITCHEN,
        RoomType.STUDY,
        RoomType.DINING,
    }
)
_ENTRANCE_PREFERRED_TYPES: tuple[RoomType, ...] = (
    RoomType.LIVING,
    RoomType.HALL,
    RoomType.DINING,
)


class MultiFloorFailureReason(str, Enum):
    """Machine-readable reason for multi-floor building generation failure."""

    EMPTY_FLOORS = "empty_floors"
    INVALID_FLOOR_ORDER = "invalid_floor_order"
    INVALID_FLOOR_ELEVATIONS = "invalid_floor_elevations"
    DUPLICATE_ID = "duplicate_id"
    FLOOR_PLACEMENT_FAILED = "floor_placement_failed"
    MISSING_STAIR_CONNECTION = "missing_stair_connection"
    INVALID_STAIR_CONNECTION = "invalid_stair_connection"
    STAIR_ALIGNMENT_FAILED = "stair_alignment_failed"
    STAIR_FOOTPRINT_CONFLICT = "stair_footprint_conflict"
    WALL_EXTRACTION_FAILED = "wall_extraction_failed"
    OPENING_PLACEMENT_FAILED = "opening_placement_failed"
    VALIDATION_FAILED = "validation_failed"


class FloorPlanRequest(PlanovaModel):
    """Input specification for a single floor in a multi-floor building request."""

    floor_spec: FloorLayoutSpec
    room_specs: list[RoomSpec] = Field(default_factory=list)
    constraint_set: LayoutConstraintSet | None = None
    existing_layout: FloorLayout | None = None


class StairConnectionSpec(PlanovaModel):
    """Specification of a staircase connecting two distinct floors."""

    stair_id: str = Field(min_length=1)
    from_level: int = Field(ge=0)
    to_level: int = Field(ge=0)
    from_room_id: str = Field(min_length=1)
    to_room_id: str = Field(min_length=1)
    shape: StairShape = StairShape.STRAIGHT
    width_m: float = Field(gt=0)
    run_m: float = Field(gt=0)
    rotation_deg: RotationDeg | None = None
    margin_m: float = Field(default=DEFAULT_STAIR_MARGIN_M, ge=0)

    @field_validator("stair_id", "from_room_id", "to_room_id")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("from_level", "to_level", mode="before")
    @classmethod
    def _validate_levels(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, info.field_name)

    @field_validator("width_m", "run_m", "margin_m", mode="before")
    @classmethod
    def _validate_dims(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)

    @field_validator("rotation_deg", mode="before")
    @classmethod
    def _validate_rot(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 90, 180, 270):
            raise ValueError(f"rotation_deg must be one of (0, 90, 180, 270), got {value!r}.")
        return value

    @model_validator(mode="after")
    def _validate_distinct(self) -> StairConnectionSpec:
        if self.from_level == self.to_level:
            raise ValueError(
                f"StairConnectionSpec {self.stair_id!r} must connect two distinct levels."
            )
        if self.from_room_id == self.to_room_id:
            raise ValueError(
                f"StairConnectionSpec {self.stair_id!r} must connect two distinct room IDs."
            )
        return self


class MultiFloorBuildingRequest(PlanovaModel):
    """Complete input specification for assembling a validated multi-floor building."""

    building_id: str = Field(default="bld_generated", min_length=1)
    name: str = Field(default="Generated Building", min_length=1)
    plot: Plot
    floors: list[FloorPlanRequest] = Field(default_factory=list)
    stair_connections: list[StairConnectionSpec] = Field(default_factory=list)
    auto_doors: bool = True
    auto_windows: bool = True
    door_width_m: float = Field(default=0.9, gt=0)
    entrance_door_width_m: float = Field(default=1.0, gt=0)
    door_height_m: float = Field(default=2.1, gt=0)
    window_width_m: float = Field(default=1.2, gt=0)
    window_height_m: float = Field(default=1.2, gt=0)
    window_sill_height_m: float = Field(default=0.9, ge=0)
    require_consecutive_stairs: bool = True
    grid_m: float | None = DEFAULT_GRID_M
    max_candidates_per_floor: int = Field(default=DEFAULT_MAX_CANDIDATES, ge=1)

    @field_validator("building_id", "name")
    @classmethod
    def _validate_names(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator(
        "door_width_m",
        "entrance_door_width_m",
        "door_height_m",
        "window_width_m",
        "window_height_m",
        "window_sill_height_m",
        mode="before",
    )
    @classmethod
    def _validate_opening_dims(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)

    @field_validator("max_candidates_per_floor", mode="before")
    @classmethod
    def _validate_max_cand(cls, value: Any) -> Any:
        return _reject_bool_int(value, "max_candidates_per_floor")


class StairAlignmentInfo(PlanovaModel):
    """Summary of aligned staircase geometry across two connected floors."""

    stair: Stair
    from_level: int
    to_level: int
    footprint: Rect
    common_room_overlap: Rect
    door_clearance_ok: bool = True


class MultiFloorResult(PlanovaModel):
    """Structured outcome of multi-floor building orchestration."""

    success: bool
    building: Building | None = None
    floor_layouts: dict[int, FloorLayout] = Field(default_factory=dict)
    stairs: list[StairAlignmentInfo] = Field(default_factory=list)
    validation_report: ValidationReport | None = None
    failure_reasons: tuple[MultiFloorFailureReason, ...] = ()
    messages: tuple[str, ...] = ()


def _fail(
    reasons: Sequence[MultiFloorFailureReason],
    messages: Sequence[str],
    *,
    floor_layouts: dict[int, FloorLayout] | None = None,
    stairs: list[StairAlignmentInfo] | None = None,
    validation_report: ValidationReport | None = None,
) -> MultiFloorResult:
    return MultiFloorResult(
        success=False,
        building=None,
        floor_layouts={} if floor_layouts is None else floor_layouts,
        stairs=[] if stairs is None else stairs,
        validation_report=validation_report,
        failure_reasons=tuple(dict.fromkeys(reasons)),
        messages=tuple(dict.fromkeys(messages)),
    )


def _floor_id_for(req: FloorPlanRequest) -> str:
    return req.floor_spec.floor_id or f"floor_{req.floor_spec.level:02d}"


def _build_default_constraint_set(req: FloorPlanRequest) -> LayoutConstraintSet:
    if req.constraint_set is not None:
        return req.constraint_set
    return LayoutConstraintSet(
        boundary=req.floor_spec.boundary,
        floor_specs=[req.floor_spec],
        room_specs=req.room_specs,
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )


def _validate_request_basics(
    request: MultiFloorBuildingRequest,
    tol: float,
) -> tuple[list[MultiFloorFailureReason], list[str]]:
    reasons: list[MultiFloorFailureReason] = []
    messages: list[str] = []

    if not request.floors:
        return (
            [MultiFloorFailureReason.EMPTY_FLOORS],
            ["Building request must include at least one floor."],
        )

    levels = [f.floor_spec.level for f in request.floors]
    if levels[0] != 0 or levels != sorted(levels) or len(levels) != len(set(levels)):
        reasons.append(MultiFloorFailureReason.INVALID_FLOOR_ORDER)
        messages.append(
            f"Floor levels must start at 0, be unique, and strictly increase; got {levels}."
        )

    for prev, curr in zip(request.floors, request.floors[1:]):
        if curr.floor_spec.elevation_m <= prev.floor_spec.elevation_m + tol:
            reasons.append(MultiFloorFailureReason.INVALID_FLOOR_ELEVATIONS)
            messages.append(
                f"Floor level {curr.floor_spec.level} elevation ({curr.floor_spec.elevation_m} m) "
                f"must exceed floor level {prev.floor_spec.level} elevation "
                f"({prev.floor_spec.elevation_m} m)."
            )

    # Check floor boundaries lie inside plot.buildable_area and IDs are unique.
    b = request.plot.buildable_area
    seen_ids: dict[str, str] = {request.building_id: "building"}

    def _register(entity_id: str, label: str) -> None:
        if entity_id in seen_ids:
            if MultiFloorFailureReason.DUPLICATE_ID not in reasons:
                reasons.append(MultiFloorFailureReason.DUPLICATE_ID)
            messages.append(
                f"Duplicate ID {entity_id!r} on {label} (already used by {seen_ids[entity_id]})."
            )
        else:
            seen_ids[entity_id] = label

    for freq in request.floors:
        fid = _floor_id_for(freq)
        _register(fid, f"floor {freq.floor_spec.level}")
        fb = freq.floor_spec.boundary
        if (
            fb.min_x < b.min_x - tol
            or fb.min_y < b.min_y - tol
            or fb.max_x > b.max_x + tol
            or fb.max_y > b.max_y + tol
        ):
            reasons.append(MultiFloorFailureReason.FLOOR_PLACEMENT_FAILED)
            messages.append(
                f"Floor {freq.floor_spec.level} boundary lies outside plot buildable area."
            )
        active_ids = (
            [r.spec_id for r in freq.existing_layout.rooms]
            if freq.existing_layout is not None
            else [r.id for r in freq.room_specs]
        )
        for rid in active_ids:
            _register(rid, f"room on floor {freq.floor_spec.level}")

    floor_map = {f.floor_spec.level: f for f in request.floors}
    for conn in request.stair_connections:
        _register(conn.stair_id, f"stair {conn.stair_id}")
        f_from = floor_map.get(conn.from_level)
        f_to = floor_map.get(conn.to_level)
        if f_from is None or f_to is None:
            reasons.append(MultiFloorFailureReason.INVALID_STAIR_CONNECTION)
            messages.append(
                f"Stair {conn.stair_id!r} references missing floor level "
                f"({conn.from_level} -> {conn.to_level})."
            )
            continue
        if f_to.floor_spec.elevation_m <= f_from.floor_spec.elevation_m + tol:
            reasons.append(MultiFloorFailureReason.INVALID_STAIR_CONNECTION)
            messages.append(
                f"Stair {conn.stair_id!r} destination level {conn.to_level} elevation must exceed "
                f"source level {conn.from_level} elevation."
            )
        from_types = (
            {r.spec_id: r.room_type for r in f_from.existing_layout.rooms}
            if f_from.existing_layout is not None
            else {r.id: r.room_type for r in f_from.room_specs}
        )
        to_types = (
            {r.spec_id: r.room_type for r in f_to.existing_layout.rooms}
            if f_to.existing_layout is not None
            else {r.id: r.room_type for r in f_to.room_specs}
        )
        if from_types.get(conn.from_room_id) != RoomType.STAIRCASE:
            reasons.append(MultiFloorFailureReason.INVALID_STAIR_CONNECTION)
            messages.append(
                f"Stair {conn.stair_id!r} source room {conn.from_room_id!r} must exist on floor "
                f"{conn.from_level} with type 'staircase'."
            )
        if to_types.get(conn.to_room_id) != RoomType.STAIRCASE:
            reasons.append(MultiFloorFailureReason.INVALID_STAIR_CONNECTION)
            messages.append(
                f"Stair {conn.stair_id!r} destination room {conn.to_room_id!r} must exist on floor "
                f"{conn.to_level} with type 'staircase'."
            )

    if request.require_consecutive_stairs and len(request.floors) > 1:
        connected_pairs = {
            (min(c.from_level, c.to_level), max(c.from_level, c.to_level))
            for c in request.stair_connections
        }
        for prev, curr in zip(request.floors, request.floors[1:]):
            pair = (prev.floor_spec.level, curr.floor_spec.level)
            if pair not in connected_pairs:
                reasons.append(MultiFloorFailureReason.MISSING_STAIR_CONNECTION)
                messages.append(
                    f"Missing staircase connection between consecutive floors "
                    f"{prev.floor_spec.level} and {curr.floor_spec.level}."
                )

    return reasons, messages


def _group_stair_chains(
    stair_connections: Sequence[StairConnectionSpec],
) -> list[list[StairConnectionSpec]]:
    """Group stair connections that share a (level, room_id) node into aligned chains."""
    parent: dict[tuple[int, str], tuple[int, str]] = {}

    def _find(x: tuple[int, str]) -> tuple[int, str]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: tuple[int, str], b: tuple[int, str]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for conn in stair_connections:
        n_from = (conn.from_level, conn.from_room_id)
        n_to = (conn.to_level, conn.to_room_id)
        parent.setdefault(n_from, n_from)
        parent.setdefault(n_to, n_to)
        _union(n_from, n_to)

    groups: dict[tuple[int, str], list[StairConnectionSpec]] = {}
    for conn in stair_connections:
        root = _find((conn.from_level, conn.from_room_id))
        groups.setdefault(root, []).append(conn)
    return list(groups.values())


def _common_boundary(boundaries: Sequence[Rect], tol: float) -> Rect | None:
    min_x = max(b.min_x for b in boundaries)
    min_y = max(b.min_y for b in boundaries)
    max_x = min(b.max_x for b in boundaries)
    max_y = min(b.max_y for b in boundaries)
    if max_x <= min_x + tol or max_y <= min_y + tol:
        return None
    return Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)


def _compute_core_size(
    chain: Sequence[StairConnectionSpec],
    floor_map: dict[int, FloorPlanRequest],
    tol: float,
) -> tuple[float, float] | None:
    """Compute a minimum shared ``(core_w, core_h)`` covering all stairs and room specs."""
    req_w = 0.0
    req_h = 0.0
    for conn in chain:
        rot = conn.rotation_deg if conn.rotation_deg is not None else 0
        sx, sy = (conn.width_m, conn.run_m) if rot in (0, 180) else (conn.run_m, conn.width_m)
        req_w = max(req_w, sx + 2.0 * conn.margin_m)
        req_h = max(req_h, sy + 2.0 * conn.margin_m)

    nodes: set[tuple[int, str]] = set()
    for conn in chain:
        nodes.add((conn.from_level, conn.from_room_id))
        nodes.add((conn.to_level, conn.to_room_id))

    for level, rid in nodes:
        freq = floor_map[level]
        spec = next((r for r in freq.room_specs if r.id == rid), None)
        if spec is None:
            continue
        req_w = max(req_w, spec.width.min_m)
        req_h = max(req_h, spec.length.min_m)
        if req_w * req_h < spec.area.min_m2 - tol:
            scale = math.sqrt(spec.area.min_m2 / (req_w * req_h))
            req_w *= scale
            req_h *= scale

    return (req_w, req_h)


def _snap_up(value: float, grid_m: float | None) -> float:
    if grid_m is None:
        return value
    steps = math.ceil((value - 1e-12) / grid_m)
    return round(steps * grid_m, 6)


def _core_candidates(
    common: Rect,
    core_w: float,
    core_h: float,
    grid_m: float | None,
    tol: float,
) -> list[tuple[str, Rect]]:
    """Return deterministic edge-aligned core rects ``(edge_name, core_rect)``."""
    cw = _snap_up(core_w, grid_m)
    ch = _snap_up(core_h, grid_m)
    com_w, com_h = rect_dimensions(common)
    if cw > com_w + tol or ch > com_h + tol:
        return []
    cw = min(cw, com_w)
    ch = min(ch, com_h)

    return [
        ("west", Rect(min_x=common.min_x, min_y=common.min_y, max_x=common.min_x + cw, max_y=common.min_y + ch)),
        ("east", Rect(min_x=common.max_x - cw, min_y=common.min_y, max_x=common.max_x, max_y=common.min_y + ch)),
        ("south", Rect(min_x=common.min_x, min_y=common.min_y, max_x=common.min_x + cw, max_y=common.min_y + ch)),
        ("north", Rect(min_x=common.min_x, min_y=common.max_y - ch, max_x=common.min_x + cw, max_y=common.max_y)),
        ("west_full", Rect(min_x=common.min_x, min_y=common.min_y, max_x=common.min_x + cw, max_y=common.max_y)),
        ("east_full", Rect(min_x=common.max_x - cw, min_y=common.min_y, max_x=common.max_x, max_y=common.max_y)),
    ]


def _subtract_strip(boundary: Rect, core: Rect, edge: str, tol: float) -> tuple[Rect, Rect | None] | None:
    """Split ``boundary`` into ``(main_rect, pocket_rect)`` leaving ``core`` reserved."""
    if edge in ("west", "west_full"):
        if core.max_x >= boundary.max_x - tol:
            return None
        main = Rect(min_x=core.max_x, min_y=boundary.min_y, max_x=boundary.max_x, max_y=boundary.max_y)
        pocket = (
            Rect(min_x=boundary.min_x, min_y=core.max_y, max_x=core.max_x, max_y=boundary.max_y)
            if edge == "west" and boundary.max_y - core.max_y > tol
            else None
        )
        return main, pocket
    if edge in ("east", "east_full"):
        if core.min_x <= boundary.min_x + tol:
            return None
        main = Rect(min_x=boundary.min_x, min_y=boundary.min_y, max_x=core.min_x, max_y=boundary.max_y)
        pocket = (
            Rect(min_x=core.min_x, min_y=core.max_y, max_x=boundary.max_x, max_y=boundary.max_y)
            if edge == "east" and boundary.max_y - core.max_y > tol
            else None
        )
        return main, pocket
    if edge == "south":
        if core.max_y >= boundary.max_y - tol:
            return None
        main = Rect(min_x=boundary.min_x, min_y=core.max_y, max_x=boundary.max_x, max_y=boundary.max_y)
        pocket = (
            Rect(min_x=core.max_x, min_y=boundary.min_y, max_x=boundary.max_x, max_y=core.max_y)
            if boundary.max_x - core.max_x > tol
            else None
        )
        return main, pocket
    if edge == "north":
        if core.min_y <= boundary.min_y + tol:
            return None
        main = Rect(min_x=boundary.min_x, min_y=boundary.min_y, max_x=boundary.max_x, max_y=core.min_y)
        pocket = (
            Rect(min_x=core.max_x, min_y=core.min_y, max_x=boundary.max_x, max_y=boundary.max_y)
            if boundary.max_x - core.max_x > tol
            else None
        )
        return main, pocket
    return None


def _place_floor_with_reserved_stair(
    freq: FloorPlanRequest,
    reserved_stairs: dict[str, tuple[str, Rect]],
    *,
    grid_m: float | None,
    max_candidates: int,
    tol: float,
) -> FloorLayout | None:
    """Place non-stair rooms around pre-aligned staircase core rectangle(s)."""
    fid = _floor_id_for(freq)
    level = freq.floor_spec.level
    boundary = freq.floor_spec.boundary
    cs = _build_default_constraint_set(freq)

    if freq.existing_layout is not None:
        return freq.existing_layout

    if not reserved_stairs:
        res = place_single_floor_rooms(
            boundary,
            freq.room_specs,
            cs,
            floor_level=level,
            floor_id=fid,
            grid_m=grid_m,
            max_candidates=max_candidates,
            eps=tol,
        )
        return res.floor_layout if res.success else None

    if len(reserved_stairs) > 1:
        # Multi-core simultaneous reservation is not supported by strip subtraction yet.
        return None

    stair_rid, (edge_name, core_rect) = next(iter(reserved_stairs.items()))
    stair_spec = next(s for s in freq.room_specs if s.id == stair_rid)
    other_specs = [s for s in freq.room_specs if s.id != stair_rid]

    stair_placed = PlacedRoom(
        spec_id=stair_spec.id,
        room_type=stair_spec.room_type,
        name=stair_spec.name,
        subtype=stair_spec.subtype,
        floor_level=level,
        floor_id=fid,
        bounds=core_rect,
        rotation_deg=0,
        properties=dict(stair_spec.properties),
    )

    if not other_specs:
        fl = FloorLayout(floor_id=fid, level=level, boundary=boundary, rooms=[stair_placed])
        return fl if evaluate_floor_layout(fl, cs, eps=tol).is_feasible else None

    split = _subtract_strip(boundary, core_rect, edge_name, tol)
    if split is None:
        return None
    main_rect, pocket_rect = split

    # Strategy 1: place all remaining rooms inside main_rect (works for full strip or residual).
    other_cs = cs.model_copy(
        update={
            "boundary": main_rect,
            "room_specs": other_specs,
            "adjacencies": [
                a for a in cs.adjacencies if a.room_a_id != stair_rid and a.room_b_id != stair_rid
            ],
            "separations": [
                s for s in cs.separations if s.room_a_id != stair_rid and s.room_b_id != stair_rid
            ],
            "floor_restrictions": [
                fr for fr in cs.floor_restrictions if fr.room_id != stair_rid
            ],
            "direction_preferences": [
                dp for dp in cs.direction_preferences if dp.room_id != stair_rid
            ],
            "exterior_walls": [ew for ew in cs.exterior_walls if ew.room_id != stair_rid],
            "connectivity": (
                None
                if cs.connectivity is None
                else cs.connectivity.model_copy(
                    update={
                        "root_room_id": (
                            None
                            if cs.connectivity.root_room_id == stair_rid
                            else cs.connectivity.root_room_id
                        )
                    }
                )
            ),
        }
    )

    if pocket_rect is None:
        res = place_single_floor_rooms(
            main_rect,
            other_specs,
            other_cs,
            floor_level=level,
            floor_id=fid,
            grid_m=grid_m,
            max_candidates=max_candidates,
            eps=tol,
        )
        if res.success and res.floor_layout is not None:
            combined = FloorLayout(
                floor_id=fid,
                level=level,
                boundary=boundary,
                rooms=[stair_placed, *res.floor_layout.rooms],
            )
            if evaluate_floor_layout(combined, cs, eps=tol).is_feasible:
                return combined

    # Strategy 2: fill pocket_rect with one compatible non-stair room, place rest in main_rect.
    if pocket_rect is not None:
        for pocket_spec in sorted(other_specs, key=lambda s: (s.area.min_m2, s.id)):
            pocket_cs = cs.model_copy(
                update={
                    "boundary": pocket_rect,
                    "room_specs": [pocket_spec],
                    "adjacencies": [],
                    "separations": [],
                    "floor_restrictions": [],
                    "direction_preferences": [],
                    "exterior_walls": [],
                    "connectivity": None,
                }
            )
            p_res = place_single_floor_rooms(
                pocket_rect,
                [pocket_spec],
                pocket_cs,
                floor_level=level,
                floor_id=fid,
                grid_m=grid_m,
                max_candidates=16,
                eps=tol,
            )
            if not p_res.success or p_res.floor_layout is None:
                continue
            rem_specs = [s for s in other_specs if s.id != pocket_spec.id]
            if not rem_specs:
                combined = FloorLayout(
                    floor_id=fid,
                    level=level,
                    boundary=boundary,
                    rooms=[stair_placed, *p_res.floor_layout.rooms],
                )
                if evaluate_floor_layout(combined, cs, eps=tol).is_feasible:
                    return combined
                continue
            rem_cs = cs.model_copy(
                update={
                    "boundary": main_rect,
                    "room_specs": rem_specs,
                    "adjacencies": [
                        a
                        for a in cs.adjacencies
                        if a.room_a_id in {s.id for s in rem_specs}
                        and a.room_b_id in {s.id for s in rem_specs}
                    ],
                    "separations": [
                        s
                        for s in cs.separations
                        if s.room_a_id in {sp.id for sp in rem_specs}
                        and s.room_b_id in {sp.id for sp in rem_specs}
                    ],
                    "floor_restrictions": [],
                    "direction_preferences": [],
                    "exterior_walls": [],
                    "connectivity": ConnectivityConstraint(priority=ConstraintPriority.HARD),
                }
            )
            r_res = place_single_floor_rooms(
                main_rect,
                rem_specs,
                rem_cs,
                floor_level=level,
                floor_id=fid,
                grid_m=grid_m,
                max_candidates=max_candidates,
                eps=tol,
            )
            if r_res.success and r_res.floor_layout is not None:
                combined = FloorLayout(
                    floor_id=fid,
                    level=level,
                    boundary=boundary,
                    rooms=[stair_placed, *p_res.floor_layout.rooms, *r_res.floor_layout.rooms],
                )
                if evaluate_floor_layout(combined, cs, eps=tol).is_feasible:
                    return combined

        # Fallback: try main_rect with all other rooms leaving pocket residual (if footprint valid).
        res = place_single_floor_rooms(
            main_rect,
            other_specs,
            other_cs,
            floor_level=level,
            floor_id=fid,
            grid_m=grid_m,
            max_candidates=max_candidates,
            eps=tol,
        )
        if res.success and res.floor_layout is not None:
            combined = FloorLayout(
                floor_id=fid,
                level=level,
                boundary=boundary,
                rooms=[stair_placed, *res.floor_layout.rooms],
            )
            if evaluate_floor_layout(combined, cs, eps=tol).is_feasible:
                return combined

    return None


def _compute_floor_footprint(schema_rooms: Sequence[Room], boundary: Rect, tol: float) -> Rect | Polygon:
    """Return ``boundary`` if rooms fill it tightly, else the merged room polygon."""
    room_polys = [polygon_to_shapely(r.polygon) for r in schema_rooms]
    b_area = (boundary.max_x - boundary.min_x) * (boundary.max_y - boundary.min_y)
    total_area = math.fsum(p.area for p in room_polys)
    if abs(total_area - b_area) <= tol:
        return boundary
    merged = unary_union(room_polys)
    if isinstance(merged, Polygon) and merged.is_valid and not merged.is_empty:
        return merged
    return boundary


def _populate_floor_openings(
    floor_level: int,
    height_m: float,
    rooms: Sequence[Room],
    walls: list[Wall],
    *,
    stairs_on_floor: Sequence[Stair],
    request: MultiFloorBuildingRequest,
    reserved_ids: set[str],
    tol: float,
) -> tuple[list[Wall], list[Door], list[Window], bool, str | None]:
    """Place entrance door, BFS-spanning interior doors, and optional exterior windows."""
    updated_walls = list(walls)
    wall_index = {w.id: idx for idx, w in enumerate(updated_walls)}
    doors: list[Door] = []
    windows: list[Window] = []
    openings_by_wall: dict[str, list[Door | Window]] = {w.id: [] for w in updated_walls}
    room_map = {r.id: r for r in rooms}
    stair_polys = [
        stair_footprint(s.position, s.width_m, s.run_m, s.rotation_deg) for s in stairs_on_floor
    ]
    door_clearance_ok = True

    def _next_id(prefix: str, counter: list[int]) -> str:
        while True:
            cand = f"{prefix}_{floor_level}_{counter[0]:03d}"
            counter[0] += 1
            if cand not in reserved_ids:
                return cand

    door_counter = [1]
    win_counter = [1]

    def _clearance_hits_stair(wall: Wall, offset_m: float, width_m: float, room: Room) -> bool:
        if not stair_polys or room.type != RoomType.STAIRCASE:
            return False
        rect = door_clearance_rect(
            wall.start,
            wall.end,
            offset_m,
            width_m,
            polygon_to_shapely(room.polygon),
            clearance_m=DOOR_CLEARANCE_M,
            eps=tol,
        )
        if rect is None:
            return False
        return any(polygons_overlap(rect, sp, eps=tol) for sp in stair_polys)

    # 1. Entrance door on ground floor
    root_room_id: str | None = None
    if request.auto_doors:
        if floor_level == 0:
            ext_candidates = [w for w in updated_walls if w.kind.value == "exterior" and w.room_ids]
            ext_candidates.sort(
                key=lambda w: (
                    (
                        _ENTRANCE_PREFERRED_TYPES.index(room_map[w.room_ids[0]].type)
                        if room_map[w.room_ids[0]].type in _ENTRANCE_PREFERRED_TYPES
                        else len(_ENTRANCE_PREFERRED_TYPES)
                    ),
                    -wall_length(w.start, w.end),
                    w.id,
                )
            )
            placed_entrance: Door | None = None
            for w in ext_candidates:
                target_rid = w.room_ids[0]
                for margin in (DEFAULT_EDGE_MARGIN_M, 0.0):
                    d = place_door_on_wall(
                        w,
                        door_id=_next_id("door", door_counter),
                        width_m=request.entrance_door_width_m,
                        height_m=request.door_height_m,
                        swing=DoorSwing.LEFT,
                        opens_into_room_id=target_rid,
                        existing_openings=openings_by_wall[w.id],
                        floor_height_m=height_m,
                        edge_margin_m=margin,
                        reserved_ids=reserved_ids,
                        eps=tol,
                    )
                    if d is not None:
                        reserved_ids.add(d.id)
                        placed_entrance = d
                        idx = wall_index[w.id]
                        updated_walls[idx] = attach_opening_to_wall(updated_walls[idx], d)
                        openings_by_wall[w.id].append(d)
                        doors.append(d)
                        root_room_id = target_rid
                        if _clearance_hits_stair(w, d.offset_m, d.width_m, room_map[target_rid]):
                            door_clearance_ok = False
                        break
                if placed_entrance is not None:
                    break
            if placed_entrance is None:
                return (
                    updated_walls,
                    doors,
                    windows,
                    False,
                    f"Could not place entrance door on floor level {floor_level}.",
                )
        else:
            stair_rooms = sorted(r.id for r in rooms if r.type == RoomType.STAIRCASE)
            root_room_id = stair_rooms[0] if stair_rooms else (rooms[0].id if rooms else None)

        # 2. Interior doors via BFS spanning tree from root_room_id
        if root_room_id is not None and len(rooms) > 1:
            int_edges: dict[str, list[tuple[str, Wall]]] = {r.id: [] for r in rooms}
            for w in updated_walls:
                if w.kind.value == "interior" and len(w.room_ids) == 2:
                    ra, rb = w.room_ids
                    int_edges[ra].append((rb, w))
                    int_edges[rb].append((ra, w))

            visited: set[str] = {root_room_id}
            queue: deque[str] = deque([root_room_id])
            while queue:
                curr = queue.popleft()
                neighbors = sorted(
                    int_edges[curr],
                    key=lambda item: (-wall_length(item[1].start, item[1].end), item[0], item[1].id),
                )
                for nbr_id, w in neighbors:
                    if nbr_id in visited:
                        continue
                    placed_door: Door | None = None
                    for margin in (DEFAULT_EDGE_MARGIN_M, 0.0):
                        d = place_door_on_wall(
                            w,
                            door_id=_next_id("door", door_counter),
                            width_m=request.door_width_m,
                            height_m=request.door_height_m,
                            swing=DoorSwing.RIGHT,
                            opens_into_room_id=nbr_id,
                            existing_openings=openings_by_wall[w.id],
                            floor_height_m=height_m,
                            edge_margin_m=margin,
                            reserved_ids=reserved_ids,
                            eps=tol,
                        )
                        if d is not None:
                            reserved_ids.add(d.id)
                            placed_door = d
                            idx = wall_index[w.id]
                            updated_walls[idx] = attach_opening_to_wall(updated_walls[idx], d)
                            openings_by_wall[w.id].append(d)
                            doors.append(d)
                            if _clearance_hits_stair(
                                w, d.offset_m, d.width_m, room_map[nbr_id]
                            ) or _clearance_hits_stair(
                                w, d.offset_m, d.width_m, room_map[curr]
                            ):
                                door_clearance_ok = False
                            break
                    if placed_door is not None:
                        visited.add(nbr_id)
                        queue.append(nbr_id)

    # 3. Optional exterior windows for daylight rooms
    if request.auto_windows:
        windowed_rooms: set[str] = set()
        for w in sorted(updated_walls, key=lambda item: (-wall_length(item.start, item.end), item.id)):
            if w.kind.value != "exterior" or len(w.room_ids) != 1:
                continue
            rid = w.room_ids[0]
            if rid in windowed_rooms or room_map[rid].type not in _DAYLIGHT_ROOM_TYPES:
                continue
            win = place_window_on_wall(
                w,
                window_id=_next_id("win", win_counter),
                width_m=request.window_width_m,
                height_m=request.window_height_m,
                sill_height_m=request.window_sill_height_m,
                existing_openings=openings_by_wall[w.id],
                floor_height_m=height_m,
                reserved_ids=reserved_ids,
                eps=tol,
            )
            if win is not None:
                reserved_ids.add(win.id)
                idx = wall_index[w.id]
                updated_walls[idx] = attach_opening_to_wall(updated_walls[idx], win)
                openings_by_wall[w.id].append(win)
                windows.append(win)
                windowed_rooms.add(rid)

    return updated_walls, doors, windows, door_clearance_ok, None


def generate_multifloor_building(
    request: MultiFloorBuildingRequest,
    *,
    eps: float = DEFAULT_EPS,
) -> MultiFloorResult:
    """Orchestrate multi-floor layout placement, stair alignment, walls, openings, and validation."""
    tol = _reject_bool_non_finite(eps, "eps")
    if tol <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps!r}.")

    # Step 1: Validate building-level inputs
    reasons, messages = _validate_request_basics(request, tol)
    if reasons:
        return _fail(reasons, messages)

    floor_map = {f.floor_spec.level: f for f in request.floors}
    stair_chains = _group_stair_chains(request.stair_connections)

    # Step 2: Determine aligned staircase core layouts (skipping floors with existing_layout)
    generated_floor_layouts: dict[int, FloorLayout] = {}
    for freq in request.floors:
        if freq.existing_layout is not None:
            generated_floor_layouts[freq.floor_spec.level] = freq.existing_layout

    if stair_chains:
        if len(stair_chains) > 1 and any(
            freq.existing_layout is None for freq in request.floors
        ):
            return _fail(
                [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                ["Multiple independent staircase chains require pre-placed existing_layout floors."],
            )

        chain = stair_chains[0]
        chain_levels = sorted(
            {c.from_level for c in chain} | {c.to_level for c in chain}
        )
        chain_nodes: dict[int, str] = {}
        for c in chain:
            if c.from_level in chain_nodes and chain_nodes[c.from_level] != c.from_room_id:
                return _fail(
                    [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    [f"Multiple staircase rooms referenced on floor level {c.from_level}."],
                )
            if c.to_level in chain_nodes and chain_nodes[c.to_level] != c.to_room_id:
                return _fail(
                    [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    [f"Multiple staircase rooms referenced on floor level {c.to_level}."],
                )
            chain_nodes[c.from_level] = c.from_room_id
            chain_nodes[c.to_level] = c.to_room_id

        # Only auto-reserve a stair core if at least one floor in the chain is generated.
        if any(lvl not in generated_floor_layouts for lvl in chain_levels):
            common = _common_boundary(
                [floor_map[lvl].floor_spec.boundary for lvl in chain_levels], tol
            )
            if common is None:
                return _fail(
                    [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    ["Connected floors have no overlapping buildable boundary."],
                )
            core_size = _compute_core_size(chain, floor_map, tol)
            if core_size is None:
                return _fail(
                    [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    ["Could not compute a shared staircase core size."],
                )
            core_cands = _core_candidates(common, core_size[0], core_size[1], request.grid_m, tol)
            if not core_cands:
                return _fail(
                    [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    [
                        f"Required staircase core ({core_size[0]:.3f} x {core_size[1]:.3f} m) "
                        f"does not fit inside common floor boundary."
                    ],
                )

            placed_chain: dict[int, FloorLayout] | None = None
            for edge_name, core_rect in core_cands:
                trial: dict[int, FloorLayout] = {}
                ok = True
                for lvl in chain_levels:
                    freq = floor_map[lvl]
                    if freq.existing_layout is not None:
                        trial[lvl] = freq.existing_layout
                        continue
                    rid = chain_nodes[lvl]
                    fl = _place_floor_with_reserved_stair(
                        freq,
                        {rid: (edge_name, core_rect)},
                        grid_m=request.grid_m,
                        max_candidates=request.max_candidates_per_floor,
                        tol=tol,
                    )
                    if fl is None:
                        ok = False
                        break
                    trial[lvl] = fl
                if ok:
                    placed_chain = trial
                    break

            if placed_chain is None:
                return _fail(
                    [MultiFloorFailureReason.FLOOR_PLACEMENT_FAILED, MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                    ["Could not place rooms around an aligned staircase core across connected floors."],
                )
            generated_floor_layouts.update(placed_chain)

    # Step 3: Generate any remaining unplaced floors without stair reservations
    for freq in request.floors:
        lvl = freq.floor_spec.level
        if lvl in generated_floor_layouts:
            continue
        fl = _place_floor_with_reserved_stair(
            freq,
            {},
            grid_m=request.grid_m,
            max_candidates=request.max_candidates_per_floor,
            tol=tol,
        )
        if fl is None:
            return _fail(
                [MultiFloorFailureReason.FLOOR_PLACEMENT_FAILED],
                [f"Room placement failed on floor level {lvl}."],
                floor_layouts=generated_floor_layouts,
            )
        generated_floor_layouts[lvl] = fl

    # Step 4: Build draft Floor objects (walls & rooms synced) before placing stairs
    reserved_ids: set[str] = {request.building_id}
    draft_floors: dict[int, Floor] = {}
    walls_by_level: dict[int, list[Wall]] = {}
    rooms_by_level: dict[int, list[Room]] = {}

    for freq in request.floors:
        lvl = freq.floor_spec.level
        fid = _floor_id_for(freq)
        reserved_ids.add(fid)
        fl = generated_floor_layouts[lvl]
        schema_rooms = fl.to_schema_rooms()
        footprint = _compute_floor_footprint(schema_rooms, freq.floor_spec.boundary, tol)
        try:
            walls, room_wall_ids = extract_atomic_walls(
                schema_rooms,
                footprint,
                id_prefix=f"wall_{lvl}",
                reserved_ids=reserved_ids,
                eps=tol,
            )
        except WallTopologyError as exc:
            return _fail(
                [MultiFloorFailureReason.WALL_EXTRACTION_FAILED],
                [f"Wall extraction failed on floor level {lvl}: {exc.message}"],
                floor_layouts=generated_floor_layouts,
            )
        for w in walls:
            reserved_ids.add(w.id)
        synced_rooms = [
            r.model_copy(update={"wall_ids": room_wall_ids[r.id]}) for r in schema_rooms
        ]
        for r in synced_rooms:
            reserved_ids.add(r.id)
        walls_by_level[lvl] = walls
        rooms_by_level[lvl] = synced_rooms
        draft_floors[lvl] = Floor(
            id=fid,
            level=lvl,
            elevation_m=freq.floor_spec.elevation_m,
            height_m=freq.floor_spec.height_m,
            rooms=synced_rooms,
            walls=walls,
        )

    # Step 5: Place and validate staircases across connected floors
    stair_infos: list[StairAlignmentInfo] = []
    stairs_by_level: dict[int, list[Stair]] = {f.floor_spec.level: [] for f in request.floors}
    for conn in request.stair_connections:
        f_from = draft_floors[conn.from_level]
        f_to = draft_floors[conn.to_level]
        r_from = next(r for r in f_from.rooms if r.id == conn.from_room_id)
        r_to = next(r for r in f_to.rooms if r.id == conn.to_room_id)
        try:
            stair = place_stair_between_floors(
                f_from,
                f_to,
                r_from,
                r_to,
                stair_id=conn.stair_id,
                shape=conn.shape,
                width_m=conn.width_m,
                run_m=conn.run_m,
                rotation_deg=conn.rotation_deg,
                margin_m=conn.margin_m,
                reserved_ids=reserved_ids - {conn.stair_id},
                require_ascending=True,
                strict_rise=True,
                eps=tol,
            )
        except ValueError as exc:
            return _fail(
                [MultiFloorFailureReason.INVALID_STAIR_CONNECTION],
                [f"Stair {conn.stair_id!r} placement error: {exc}"],
                floor_layouts=generated_floor_layouts,
            )
        if stair is None:
            return _fail(
                [MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED],
                [
                    f"Stair {conn.stair_id!r} ({conn.width_m} x {conn.run_m} m) does not fit "
                    f"inside aligned staircase rooms {conn.from_room_id!r} (level {conn.from_level}) "
                    f"and {conn.to_room_id!r} (level {conn.to_level})."
                ],
                floor_layouts=generated_floor_layouts,
            )
        issues = validate_stair_placement(stair, f_from, f_to, strict_rise=True, require_ascending=True, eps=tol)
        if issues:
            return _fail(
                [MultiFloorFailureReason.STAIR_FOOTPRINT_CONFLICT],
                issues,
                floor_layouts=generated_floor_layouts,
            )

        fp_poly = stair_footprint(stair.position, stair.width_m, stair.run_m, stair.rotation_deg)
        min_x, min_y, max_x, max_y = fp_poly.bounds
        fp_rect = Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)
        from_poly = polygon_to_shapely(r_from.polygon)
        to_poly = polygon_to_shapely(r_to.polygon)
        ov_bounds = from_poly.intersection(to_poly).bounds
        ov_rect = Rect(min_x=ov_bounds[0], min_y=ov_bounds[1], max_x=ov_bounds[2], max_y=ov_bounds[3])
        if not (polygon_covers(from_poly, fp_poly, eps=tol) and polygon_covers(to_poly, fp_poly, eps=tol)):
            return _fail(
                [MultiFloorFailureReason.STAIR_FOOTPRINT_CONFLICT],
                [f"Stair {stair.id!r} footprint violates containment."],
                floor_layouts=generated_floor_layouts,
            )

        reserved_ids.add(stair.id)
        draft_floors[conn.from_level] = attach_stair_to_floor(draft_floors[conn.from_level], stair)
        stairs_by_level[conn.from_level].append(stair)
        stair_infos.append(
            StairAlignmentInfo(
                stair=stair,
                from_level=conn.from_level,
                to_level=conn.to_level,
                footprint=fp_rect,
                common_room_overlap=ov_rect,
                door_clearance_ok=True,
            )
        )

    # Step 6: Place doors & optional windows on each floor
    final_floors: list[Floor] = []
    clearance_by_level: dict[int, bool] = {}
    for freq in request.floors:
        lvl = freq.floor_spec.level
        fl_draft = draft_floors[lvl]
        updated_walls, doors, windows, clearance_ok, op_err = _populate_floor_openings(
            lvl,
            freq.floor_spec.height_m,
            rooms_by_level[lvl],
            walls_by_level[lvl],
            stairs_on_floor=stairs_by_level[lvl],
            request=request,
            reserved_ids=reserved_ids,
            tol=tol,
        )
        if op_err is not None:
            return _fail(
                [MultiFloorFailureReason.OPENING_PLACEMENT_FAILED],
                [op_err],
                floor_layouts=generated_floor_layouts,
                stairs=stair_infos,
            )
        clearance_by_level[lvl] = clearance_ok
        final_floors.append(
            Floor(
                id=fl_draft.id,
                level=lvl,
                elevation_m=fl_draft.elevation_m,
                height_m=fl_draft.height_m,
                rooms=rooms_by_level[lvl],
                walls=updated_walls,
                doors=doors,
                windows=windows,
                stairs=stairs_by_level[lvl],
            )
        )

    updated_infos = [
        info.model_copy(
            update={
                "door_clearance_ok": clearance_by_level.get(info.from_level, True)
                and clearance_by_level.get(info.to_level, True)
            }
        )
        for info in stair_infos
    ]

    # Step 7: Assemble and validate complete Building model
    try:
        building = Building(
            id=request.building_id,
            name=request.name,
            plot=request.plot,
            floors=final_floors,
        )
    except ValueError as exc:
        return _fail(
            [MultiFloorFailureReason.VALIDATION_FAILED],
            [str(exc)],
            floor_layouts=generated_floor_layouts,
            stairs=updated_infos,
        )

    report = validate_building(building)
    if not report.is_valid:
        return _fail(
            [MultiFloorFailureReason.VALIDATION_FAILED],
            [issue.message for issue in report.errors],
            floor_layouts=generated_floor_layouts,
            stairs=updated_infos,
            validation_report=report,
        )

    return MultiFloorResult(
        success=True,
        building=building,
        floor_layouts=generated_floor_layouts,
        stairs=updated_infos,
        validation_report=report,
        failure_reasons=(),
        messages=(),
    )
