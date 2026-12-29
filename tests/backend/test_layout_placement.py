"""Tests for Planova deterministic single-floor room placement engine."""

from __future__ import annotations

import math
from typing import Any

import pytest

from planova.layout import (
    AdjacencyConstraint,
    AreaRange,
    ConnectivityConstraint,
    ConstraintPriority,
    DimensionRange,
    DirectionPreferenceConstraint,
    ExteriorWallConstraint,
    FloorRestrictionConstraint,
    LayoutConstraintSet,
    PlacementFailureReason,
    RoomSpec,
    SeparationConstraint,
    attach_opening_to_wall,
    check_layout_invariants,
    evaluate_floor_layout,
    extract_atomic_walls,
    place_door_on_wall,
    place_single_floor_rooms,
    shared_edge_segment,
)
from planova.schema import (
    Building,
    Direction,
    DoorSwing,
    Floor,
    Plot,
    Rect,
    RoomType,
    WallKind,
)
from planova.validation import validate_building


def _seg_len(seg: tuple[Any, Any]) -> float:
    p1, p2 = seg
    return math.hypot(p2.x - p1.x, p2.y - p1.y)


# --- 1–3. Single-room, multi-room, different dimensions ---


def test_single_room_placement_exact_and_residual() -> None:
    # Exact fit: 4x5 room in 4x5 boundary
    exact_boundary = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=5.0)
    spec = RoomSpec.from_type(
        "room_001",
        RoomType.LIVING,
        area=AreaRange(min_m2=15.0, max_m2=25.0, target_m2=20.0),
        width=DimensionRange(min_m=3.0, max_m=5.0),
        length=DimensionRange(min_m=4.0, max_m=6.0),
    )
    cs = LayoutConstraintSet(boundary=exact_boundary, room_specs=[spec])
    res = place_single_floor_rooms(exact_boundary, [spec], cs, floor_level=0, floor_id="floor_00")
    assert res.success is True
    assert res.floor_layout is not None
    assert res.evaluation is not None and res.evaluation.is_feasible is True
    assert res.residual_area_m2 == pytest.approx(0.0)
    assert res.floor_layout.rooms[0].area_m2 == pytest.approx(20.0)
    assert check_layout_invariants(res.floor_layout) == []

    # Oversized boundary with max_area=20 leaves residual space cleanly
    big_boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)
    spec_capped = RoomSpec.from_type(
        "room_001",
        RoomType.BEDROOM,
        area=AreaRange(min_m2=10.0, max_m2=20.0, target_m2=16.0),
        width=DimensionRange(min_m=3.0, max_m=5.0),
        length=DimensionRange(min_m=3.0, max_m=5.0),
    )
    cs_big = LayoutConstraintSet(boundary=big_boundary, room_specs=[spec_capped])
    res_big = place_single_floor_rooms(big_boundary, [spec_capped], cs_big)
    assert res_big.success is True
    assert res_big.floor_layout is not None
    assert res_big.floor_layout.rooms[0].area_m2 <= 20.0 + 1e-6
    assert res_big.residual_area_m2 >= 80.0 - 1e-6


def test_multiple_room_placement_with_varied_dimensions() -> None:
    boundary = Rect(min_x=1.0, min_y=1.0, max_x=11.0, max_y=9.0)  # 10 x 8 = 80 m2
    living = RoomSpec.from_type("living", RoomType.LIVING)
    kitchen = RoomSpec.from_type("kitchen", RoomType.KITCHEN)
    bedroom = RoomSpec.from_type("bedroom", RoomType.BEDROOM)
    bath = RoomSpec.from_type("bath", RoomType.BATHROOM)
    specs = [living, kitchen, bedroom, bath]
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=specs,
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, specs, cs, floor_level=0, floor_id="floor_00")
    assert res.success is True
    assert res.floor_layout is not None
    assert len(res.floor_layout.rooms) == 4
    assert res.evaluation is not None and res.evaluation.is_feasible is True
    assert check_layout_invariants(res.floor_layout) == []
    assert evaluate_floor_layout(res.floor_layout, cs).is_feasible is True


# --- 4–7. Area, dimension, containment, overlap invariants ---


def test_area_and_dimension_constraints_enforced() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=8.0, max_y=6.0)
    r1 = RoomSpec.from_type(
        "r1",
        RoomType.LIVING,
        area=AreaRange(min_m2=18.0, max_m2=24.0, target_m2=22.0),
        width=DimensionRange(min_m=3.5, max_m=5.0),
        length=DimensionRange(min_m=4.5, max_m=6.0),
    )
    r2 = RoomSpec.from_type(
        "r2",
        RoomType.BEDROOM,
        area=AreaRange(min_m2=12.0, max_m2=24.0, target_m2=16.0),
        width=DimensionRange(min_m=3.0, max_m=5.0),
        length=DimensionRange(min_m=3.5, max_m=6.0),
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[r1, r2],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, [r1, r2], cs)
    assert res.success is True
    assert res.floor_layout is not None
    for room in res.floor_layout.rooms:
        spec = cs.spec_by_id(room.spec_id)
        assert spec is not None
        assert spec.area.min_m2 - 1e-6 <= room.area_m2 <= (spec.area.max_m2 or 1e9) + 1e-6
    assert check_layout_invariants(res.floor_layout) == []


def test_rotation_fit_for_non_square_boundary() -> None:
    # Wide shallow boundary (6.0 x 2.0): room width=[1.5, 2.5], length=[4.0, 5.5] fits only at 90 deg.
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=6.0, max_y=2.0)
    spec = RoomSpec.from_type(
        "corridor",
        RoomType.HALL,
        subtype="corridor",
        area=AreaRange(min_m2=6.0, max_m2=12.0, target_m2=9.0),
        width=DimensionRange(min_m=1.5, max_m=2.5),
        length=DimensionRange(min_m=4.0, max_m=5.5),
        max_aspect_ratio=4.0,
    )
    cs = LayoutConstraintSet(boundary=boundary, room_specs=[spec])
    res = place_single_floor_rooms(boundary, [spec], cs)
    assert res.success is True
    assert res.floor_layout is not None
    assert res.floor_layout.rooms[0].rotation_deg == 90


# --- 8–9. Required adjacency & required separation ---


def test_required_adjacency_between_rooms() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=9.0, max_y=6.0)
    living = RoomSpec.from_type(
        "living",
        RoomType.LIVING,
        area=AreaRange(min_m2=14.0, max_m2=28.0, target_m2=20.0),
        width=DimensionRange(min_m=3.0, max_m=6.0),
        length=DimensionRange(min_m=3.0, max_m=6.0),
    )
    kitchen = RoomSpec.from_type(
        "kitchen",
        RoomType.KITCHEN,
        area=AreaRange(min_m2=8.0, max_m2=16.0, target_m2=12.0),
        width=DimensionRange(min_m=2.0, max_m=5.0),
        length=DimensionRange(min_m=2.5, max_m=6.0),
    )
    bedroom = RoomSpec.from_type(
        "bedroom",
        RoomType.BEDROOM,
        area=AreaRange(min_m2=10.0, max_m2=22.0, target_m2=16.0),
        width=DimensionRange(min_m=2.8, max_m=6.0),
        length=DimensionRange(min_m=3.0, max_m=6.0),
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[living, kitchen, bedroom],
        adjacencies=[
            AdjacencyConstraint(
                room_a_id="living",
                room_b_id="kitchen",
                priority=ConstraintPriority.HARD,
                min_shared_edge_m=1.0,
            ),
            AdjacencyConstraint(
                room_a_id="living",
                room_b_id="bedroom",
                priority=ConstraintPriority.HARD,
                min_shared_edge_m=1.0,
            ),
        ],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, [living, kitchen, bedroom], cs)
    assert res.success is True
    assert res.floor_layout is not None
    r_liv = res.floor_layout.room_by_id("living")
    r_kit = res.floor_layout.room_by_id("kitchen")
    r_bed = res.floor_layout.room_by_id("bedroom")
    assert r_liv is not None and r_kit is not None and r_bed is not None
    seg_lk = shared_edge_segment(r_liv.bounds, r_kit.bounds)
    seg_lb = shared_edge_segment(r_liv.bounds, r_bed.bounds)
    assert seg_lk is not None and _seg_len(seg_lk) >= 1.0 - 1e-6
    assert seg_lb is not None and _seg_len(seg_lb) >= 1.0 - 1e-6


def test_required_separation_creates_gap() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=8.0)
    ra = RoomSpec.from_type(
        "ra",
        RoomType.BEDROOM,
        area=AreaRange(min_m2=9.0, max_m2=16.0, target_m2=12.0),
        width=DimensionRange(min_m=3.0, max_m=4.0),
        length=DimensionRange(min_m=3.0, max_m=4.0),
    )
    rb = RoomSpec.from_type(
        "rb",
        RoomType.BATHROOM,
        area=AreaRange(min_m2=4.0, max_m2=9.0, target_m2=6.0),
        width=DimensionRange(min_m=2.0, max_m=3.0),
        length=DimensionRange(min_m=2.0, max_m=3.0),
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[ra, rb],
        separations=[
            SeparationConstraint(
                room_a_id="ra",
                room_b_id="rb",
                priority=ConstraintPriority.HARD,
                min_distance_m=2.0,
            )
        ],
    )
    res = place_single_floor_rooms(boundary, [ra, rb], cs)
    assert res.success is True
    assert res.floor_layout is not None
    assert res.evaluation is not None and res.evaluation.is_feasible is True
    assert res.residual_area_m2 > 0.0
    assert evaluate_floor_layout(res.floor_layout, cs).is_feasible is True


# --- 10. Infeasible input & constraint failure handling ---


def test_infeasible_empty_area_and_room_exceeds_boundary() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0)  # 16 m2

    # Empty rooms
    empty_cs = LayoutConstraintSet(boundary=boundary, room_specs=[])
    r_empty = place_single_floor_rooms(boundary, [], empty_cs)
    assert r_empty.success is False
    assert r_empty.floor_layout is None
    assert PlacementFailureReason.EMPTY_ROOMS in r_empty.failure_reasons

    # Total min area exceeds boundary
    s1 = RoomSpec.from_type("r1", RoomType.BEDROOM)  # min 9 m2
    s2 = RoomSpec.from_type("r2", RoomType.BEDROOM)  # min 9 m2 -> 18 > 16
    cs_area = LayoutConstraintSet(boundary=boundary, room_specs=[s1, s2])
    r_area = place_single_floor_rooms(boundary, [s1, s2], cs_area)
    assert r_area.success is False
    assert r_area.floor_layout is None
    assert PlacementFailureReason.TOTAL_MIN_AREA_EXCEEDS_BOUNDARY in r_area.failure_reasons

    # Single room minimum dimensions cannot fit
    big = RoomSpec.from_type(
        "big",
        RoomType.GARAGE,
        area=AreaRange(min_m2=15.0, max_m2=30.0),
        width=DimensionRange(min_m=3.0, max_m=5.0),
        length=DimensionRange(min_m=5.0, max_m=7.0),
    )
    cs_big = LayoutConstraintSet(boundary=boundary, room_specs=[big])
    r_big = place_single_floor_rooms(boundary, [big], cs_big)
    assert r_big.success is False
    assert r_big.floor_layout is None
    assert PlacementFailureReason.ROOM_EXCEEDS_BOUNDARY in r_big.failure_reasons


def test_infeasible_floor_restriction_and_impossible_adjacency() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)
    locked = RoomSpec.from_type("r1", RoomType.LIVING, floor_level=1, floor_locked=True)
    cs_lock = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[locked],
        floor_restrictions=[
            FloorRestrictionConstraint(room_id="r1", allowed_levels=(1,), priority=ConstraintPriority.HARD)
        ],
    )
    res_lock = place_single_floor_rooms(boundary, [locked], cs_lock, floor_level=0)
    assert res_lock.success is False
    assert PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION in res_lock.failure_reasons

    # Impossible min_shared_edge_m exceeding room max side
    a = RoomSpec.from_type("a", RoomType.BATHROOM, area=AreaRange(min_m2=3.0, max_m2=6.0), width=DimensionRange(min_m=1.5, max_m=2.0), length=DimensionRange(min_m=2.0, max_m=3.0))
    b = RoomSpec.from_type("b", RoomType.BATHROOM, area=AreaRange(min_m2=3.0, max_m2=6.0), width=DimensionRange(min_m=1.5, max_m=2.0), length=DimensionRange(min_m=2.0, max_m=3.0))
    cs_adj = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[a, b],
        adjacencies=[
            AdjacencyConstraint(room_a_id="a", room_b_id="b", priority=ConstraintPriority.HARD, min_shared_edge_m=5.0)
        ],
    )
    res_adj = place_single_floor_rooms(boundary, [a, b], cs_adj)
    assert res_adj.success is False
    assert PlacementFailureReason.CONTRADICTORY_CONSTRAINTS in res_adj.failure_reasons


def test_infeasible_hard_separation_and_connectivity_fails_cleanly() -> None:
    # Two rooms required to be BOTH separated (min_distance_m=1.0) AND connected (shared edge)!
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=8.0)
    ra = RoomSpec.from_type("ra", RoomType.BEDROOM)
    rb = RoomSpec.from_type("rb", RoomType.BATHROOM)
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[ra, rb],
        separations=[
            SeparationConstraint(room_a_id="ra", room_b_id="rb", priority=ConstraintPriority.HARD, min_distance_m=1.0)
        ],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, [ra, rb], cs)
    assert res.success is False
    assert res.floor_layout is None
    assert PlacementFailureReason.HARD_CONSTRAINT_VIOLATION in res.failure_reasons
    assert res.evaluation is not None and not res.evaluation.is_feasible


def test_invalid_caller_arguments_raise_value_error() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=8.0, max_y=8.0)
    s1 = RoomSpec.from_type("r1", RoomType.LIVING)
    cs = LayoutConstraintSet(boundary=boundary, room_specs=[s1])

    with pytest.raises(ValueError, match="eps"):
        place_single_floor_rooms(boundary, [s1], cs, eps=0.0)
    with pytest.raises(ValueError, match="grid_m"):
        place_single_floor_rooms(boundary, [s1], cs, grid_m=0.0)
    with pytest.raises(ValueError, match="max_candidates"):
        place_single_floor_rooms(boundary, [s1], cs, max_candidates=0)
    with pytest.raises(ValueError, match="max_candidates"):
        place_single_floor_rooms(boundary, [s1], cs, max_candidates=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="floor_level"):
        place_single_floor_rooms(boundary, [s1], cs, floor_level=-1)
    with pytest.raises(ValueError, match="Duplicate RoomSpec"):
        place_single_floor_rooms(boundary, [s1, s1], cs)
    stranger = RoomSpec.from_type("stranger", RoomType.KITCHEN)
    with pytest.raises(ValueError, match="missing from constraint_set"):
        place_single_floor_rooms(boundary, [stranger], cs)


# --- 11–12. Determinism & soft preference optimization ---


def test_deterministic_output_independent_of_input_order() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=8.0)
    s1 = RoomSpec.from_type("room_a", RoomType.LIVING, preferred_direction=Direction.NORTH)
    s2 = RoomSpec.from_type("room_b", RoomType.KITCHEN)
    s3 = RoomSpec.from_type("room_c", RoomType.BEDROOM)
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[s1, s2, s3],
        direction_preferences=[
            DirectionPreferenceConstraint(room_id="room_a", direction=Direction.NORTH, priority=ConstraintPriority.SOFT, weight=2.0)
        ],
        exterior_walls=[
            ExteriorWallConstraint(room_id="room_c", priority=ConstraintPriority.SOFT, weight=1.0)
        ],
    )
    res_1 = place_single_floor_rooms(boundary, [s1, s2, s3], cs)
    res_2 = place_single_floor_rooms(boundary, [s3, s1, s2], cs)
    assert res_1.success is True and res_2.success is True
    assert res_1.floor_layout is not None and res_2.floor_layout is not None
    assert res_1.floor_layout.model_dump() == res_2.floor_layout.model_dump()
    assert res_1.score == res_2.score


def test_search_limit_reports_truncation() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=8.0)
    ra = RoomSpec.from_type("ra", RoomType.BEDROOM)
    rb = RoomSpec.from_type("rb", RoomType.BATHROOM)
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[ra, rb],
        separations=[
            SeparationConstraint(room_a_id="ra", room_b_id="rb", priority=ConstraintPriority.HARD, min_distance_m=1.0)
        ],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, [ra, rb], cs, max_candidates=1)
    assert res.success is False
    assert res.search_truncated is True
    assert res.candidates_evaluated == 1
    assert PlacementFailureReason.SEARCH_LIMIT_EXCEEDED in res.failure_reasons


# --- 13–14. End-to-end integration: placement -> walls -> doors -> Building validation ---


def test_end_to_end_placement_walls_openings_and_validation() -> None:
    boundary = Rect(min_x=1.0, min_y=1.0, max_x=9.0, max_y=6.0)  # 8 x 5 = 40 m2
    living = RoomSpec.from_type(
        "room_001",
        RoomType.LIVING,
        area=AreaRange(min_m2=15.0, max_m2=25.0, target_m2=20.0),
        width=DimensionRange(min_m=3.5, max_m=5.0),
        length=DimensionRange(min_m=4.0, max_m=5.5),
    )
    bedroom = RoomSpec.from_type(
        "room_002",
        RoomType.BEDROOM,
        area=AreaRange(min_m2=15.0, max_m2=25.0, target_m2=20.0),
        width=DimensionRange(min_m=3.5, max_m=5.0),
        length=DimensionRange(min_m=4.0, max_m=5.5),
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[living, bedroom],
        adjacencies=[
            AdjacencyConstraint(room_a_id="room_001", room_b_id="room_002", priority=ConstraintPriority.HARD, min_shared_edge_m=1.5)
        ],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    res = place_single_floor_rooms(boundary, [living, bedroom], cs, floor_level=0, floor_id="floor_00")
    assert res.success is True
    assert res.floor_layout is not None
    assert res.residual_area_m2 == pytest.approx(0.0)

    schema_rooms = res.floor_layout.to_schema_rooms()
    walls, room_wall_ids = extract_atomic_walls(schema_rooms, boundary)
    synced_rooms = [
        r.model_copy(update={"wall_ids": room_wall_ids[r.id]}) for r in schema_rooms
    ]

    ext_wall = next(w for w in walls if w.kind == WallKind.EXTERIOR and "room_001" in w.room_ids)
    int_wall = next(w for w in walls if w.kind == WallKind.INTERIOR)

    entrance = place_door_on_wall(
        ext_wall,
        door_id="door_001",
        width_m=1.0,
        height_m=2.1,
        swing=DoorSwing.LEFT,
        opens_into_room_id="room_001",
        floor_height_m=3.0,
    )
    inner_door = place_door_on_wall(
        int_wall,
        door_id="door_002",
        width_m=0.9,
        height_m=2.1,
        swing=DoorSwing.RIGHT,
        opens_into_room_id="room_002",
        floor_height_m=3.0,
    )
    assert entrance is not None and inner_door is not None

    updated_walls = []
    for wall in walls:
        if wall.id == ext_wall.id:
            wall = attach_opening_to_wall(wall, entrance)
        elif wall.id == int_wall.id:
            wall = attach_opening_to_wall(wall, inner_door)
        updated_walls.append(wall)

    floor = Floor(
        id="floor_00",
        level=0,
        elevation_m=0.0,
        height_m=3.0,
        rooms=synced_rooms,
        walls=updated_walls,
        doors=[entrance, inner_door],
    )
    building = Building(
        id="bld_gen_001",
        name="Generated 2-Room Floor",
        plot=Plot(width_m=10.0, length_m=7.0, setbacks_m={"front": 1.0, "back": 1.0, "left": 1.0, "right": 1.0}),
        floors=[floor],
    )
    report = validate_building(building)
    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []
