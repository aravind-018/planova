"""Tests for Planova solver-agnostic room models, layout constraints, and invariants."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from planova.layout import (
    DEFAULT_ROOM_PROFILES,
    ROOM_SUBTYPE_ALIASES,
    AdjacencyConstraint,
    AreaRange,
    ConnectivityConstraint,
    ConstraintKind,
    ConstraintPriority,
    DimensionRange,
    DirectionPreferenceConstraint,
    ExteriorWallConstraint,
    FloorLayout,
    FloorLayoutSpec,
    FloorRestrictionConstraint,
    LayoutConstraintSet,
    PlacedRoom,
    RoomSpec,
    RoomZone,
    SeparationConstraint,
    build_constraints_from_requirements,
    check_layout_invariants,
    default_profile_for,
    evaluate_building_layout,
    evaluate_floor_layout,
    expand_requirements_to_room_specs,
    extract_atomic_walls,
    place_stair_between_floors,
)
from planova.schema import (
    AdjacencyPreference,
    Building,
    Direction,
    Floor,
    PlotRequirement,
    Rect,
    Requirements,
    RoomRequirement,
    RoomType,
    Wall,
    WallKind,
    Point2D,
)
from planova.validation import validate_building

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


# --- Room defaults, aliases, and range models ---


def test_default_profiles_cover_every_room_type() -> None:
    assert set(DEFAULT_ROOM_PROFILES.keys()) == set(RoomType)
    profile = default_profile_for(RoomType.BEDROOM)
    orig_min = DEFAULT_ROOM_PROFILES[RoomType.BEDROOM].area.min_m2
    profile.area.min_m2 = orig_min + 1.0
    assert DEFAULT_ROOM_PROFILES[RoomType.BEDROOM].area.min_m2 == orig_min


def test_subtype_aliases_for_residential_categories() -> None:
    assert ROOM_SUBTYPE_ALIASES["toilet"] == (RoomType.BATHROOM, "toilet")
    assert ROOM_SUBTYPE_ALIASES["corridor"] == (RoomType.HALL, "corridor")
    spec = RoomSpec.from_type("room_t", RoomType.BATHROOM, subtype="toilet")
    assert spec.name == "Toilet"
    assert spec.effective_zone() == RoomZone.SERVICE
    corridor = RoomSpec.from_type("room_c", RoomType.HALL, subtype="corridor")
    assert corridor.name == "Corridor"
    assert corridor.effective_zone() == RoomZone.CIRCULATION


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, -math.inf, True, False])
def test_dimension_and_area_ranges_reject_invalid_values(bad: Any) -> None:
    with pytest.raises((ValidationError, ValueError)):
        DimensionRange(min_m=bad)
    with pytest.raises((ValidationError, ValueError)):
        AreaRange(min_m2=bad)


def test_dimension_and_area_range_ordering() -> None:
    assert DimensionRange(min_m=2.0, max_m=4.0).max_m == 4.0
    with pytest.raises(ValidationError, match="max_m"):
        DimensionRange(min_m=4.0, max_m=2.0)

    assert AreaRange(min_m2=10.0, target_m2=12.0, max_m2=20.0).target_m2 == 12.0
    with pytest.raises(ValidationError, match="max_m2"):
        AreaRange(min_m2=15.0, max_m2=10.0)
    with pytest.raises(ValidationError, match="target_m2"):
        AreaRange(min_m2=10.0, target_m2=8.0, max_m2=20.0)
    with pytest.raises(ValidationError, match="target_m2"):
        AreaRange(min_m2=10.0, target_m2=25.0, max_m2=20.0)


# --- RoomSpec validation & serialization ---


def test_valid_room_spec_and_json_round_trip() -> None:
    spec = RoomSpec.from_type(
        "room_001",
        RoomType.LIVING,
        name="Main Living",
        floor_level=0,
        floor_locked=True,
        preferred_direction=Direction.NORTH,
        tags=("public", "daylight"),
        properties={"needs_tv_wall": True},
    )
    payload = spec.model_dump_json()
    reloaded = RoomSpec.model_validate_json(payload)
    assert reloaded == spec
    assert reloaded.effective_zone() == RoomZone.PUBLIC


def test_room_spec_rejects_invalid_type_and_inconsistent_bounds() -> None:
    with pytest.raises(ValueError, match="Unsupported room type"):
        RoomSpec.from_type("r1", "spaceship")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="floor_level"):
        RoomSpec.from_type("r1", RoomType.BEDROOM, floor_locked=True)

    # max width * max length (2*2=4) < min area (9)
    with pytest.raises(ValidationError, match="smaller than area.min_m2"):
        RoomSpec.from_type(
            "r1",
            RoomType.BEDROOM,
            area=AreaRange(min_m2=9.0, max_m2=16.0),
            width=DimensionRange(min_m=1.5, max_m=2.0),
            length=DimensionRange(min_m=1.5, max_m=2.0),
        )

    # min width * min length (4*4=16) > max area (12)
    with pytest.raises(ValidationError, match="exceeds area.max_m2"):
        RoomSpec.from_type(
            "r1",
            RoomType.BEDROOM,
            area=AreaRange(min_m2=8.0, max_m2=12.0),
            width=DimensionRange(min_m=4.0, max_m=5.0),
            length=DimensionRange(min_m=4.0, max_m=5.0),
        )

    # Blank ID / name / bool floor_level / invalid aspect ratio
    with pytest.raises(ValidationError):
        RoomSpec.from_type("   ", RoomType.KITCHEN)
    with pytest.raises(ValidationError):
        RoomSpec.from_type("r1", RoomType.KITCHEN, floor_level=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RoomSpec.from_type("r1", RoomType.KITCHEN, max_aspect_ratio=0.5)


# --- PlacedRoom & FloorLayout ---


def test_placed_room_derived_properties_and_round_trip() -> None:
    placed = PlacedRoom(
        spec_id="room_001",
        room_type=RoomType.LIVING,
        name="Living",
        floor_level=0,
        floor_id="floor_00",
        bounds=Rect(min_x=1.0, min_y=2.0, max_x=5.0, max_y=7.0),
        rotation_deg=90,
    )
    assert placed.width_m == pytest.approx(4.0)
    assert placed.length_m == pytest.approx(5.0)
    assert placed.area_m2 == pytest.approx(20.0)
    assert placed.aspect_ratio == pytest.approx(1.25)
    assert placed.center == Point2D(x=3.0, y=4.5)

    # Round-trip JSON with computed fields stripped & recomputed cleanly.
    raw = json.loads(placed.model_dump_json())
    raw["area_m2"] = 999.0
    reloaded = PlacedRoom.model_validate(raw)
    assert reloaded.area_m2 == pytest.approx(20.0)

    # Conversion to/from schema.Room
    schema_room = placed.to_schema_room()
    assert schema_room.id == "room_001"
    assert schema_room.area_m2 == pytest.approx(20.0)
    back = PlacedRoom.from_schema_room(schema_room, floor_level=0, floor_id="floor_00", rotation_deg=90)
    assert back.bounds == placed.bounds
    assert back.rotation_deg == 90


def test_placed_room_rejects_invalid_rotation_and_bool_level() -> None:
    with pytest.raises(ValidationError):
        PlacedRoom(
            spec_id="r1",
            room_type=RoomType.LIVING,
            name="Living",
            floor_level=0,
            bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0),
            rotation_deg=45,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        PlacedRoom(
            spec_id="r1",
            room_type=RoomType.LIVING,
            name="Living",
            floor_level=True,  # type: ignore[arg-type]
            bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0),
        )


def test_floor_layout_serialization_and_derived_areas() -> None:
    r1 = PlacedRoom(
        spec_id="r1",
        room_type=RoomType.LIVING,
        name="Living",
        floor_level=0,
        bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=5.0),
    )
    r2 = PlacedRoom(
        spec_id="r2",
        room_type=RoomType.KITCHEN,
        name="Kitchen",
        floor_level=0,
        bounds=Rect(min_x=4.0, min_y=0.0, max_x=7.0, max_y=5.0),
    )
    fl = FloorLayout(
        floor_id="floor_00",
        level=0,
        boundary=Rect(min_x=0.0, min_y=0.0, max_x=7.0, max_y=5.0),
        rooms=[r1, r2],
    )
    assert fl.total_room_area_m2 == pytest.approx(35.0)
    assert fl.boundary_area_m2 == pytest.approx(35.0)
    assert fl.room_by_id("r2") == r2
    assert fl.room_by_id("missing") is None
    assert FloorLayout.model_validate_json(fl.model_dump_json()).total_room_area_m2 == pytest.approx(35.0)


# --- Constraint models ---


def test_constraint_models_validation_and_conflicts() -> None:
    # Self-pair rejected
    with pytest.raises(ValidationError, match="distinct"):
        AdjacencyConstraint(room_a_id="r1", room_b_id="r1")
    with pytest.raises(ValidationError, match="distinct"):
        SeparationConstraint(room_a_id="r1", room_b_id="r1")

    # FloorRestriction deduplicates & sorts, rejects empty/negative/bool
    fr = FloorRestrictionConstraint(room_id="r1", allowed_levels=(2, 0, 2))
    assert fr.allowed_levels == (0, 2)
    with pytest.raises(ValidationError):
        FloorRestrictionConstraint(room_id="r1", allowed_levels=())
    with pytest.raises(ValidationError):
        FloorRestrictionConstraint(room_id="r1", allowed_levels=(True,))  # type: ignore[arg-type]

    r1 = RoomSpec.from_type("r1", RoomType.LIVING)
    r2 = RoomSpec.from_type("r2", RoomType.BATHROOM)
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)

    # Unknown room reference rejected
    with pytest.raises(ValidationError, match="unknown room ID"):
        LayoutConstraintSet(
            boundary=boundary,
            room_specs=[r1],
            adjacencies=[AdjacencyConstraint(room_a_id="r1", room_b_id="r_missing")],
        )

    # Contradictory HARD adjacency + separation rejected
    with pytest.raises(ValidationError, match="Contradictory HARD"):
        LayoutConstraintSet(
            boundary=boundary,
            room_specs=[r1, r2],
            adjacencies=[
                AdjacencyConstraint(room_a_id="r1", room_b_id="r2", priority=ConstraintPriority.HARD)
            ],
            separations=[
                SeparationConstraint(room_a_id="r2", room_b_id="r1", priority=ConstraintPriority.HARD)
            ],
        )

    # SOFT adjacency + HARD separation is allowed (non-contradictory)
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[r1, r2],
        adjacencies=[
            AdjacencyConstraint(room_a_id="r1", room_b_id="r2", priority=ConstraintPriority.SOFT)
        ],
        separations=[
            SeparationConstraint(room_a_id="r1", room_b_id="r2", priority=ConstraintPriority.HARD)
        ],
    )
    assert LayoutConstraintSet.model_validate_json(cs.model_dump_json()).spec_by_id("r1") == r1


# --- Invariant and hard/soft evaluation ---


def test_evaluate_hard_and_soft_constraints_and_penalties() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)
    s_living = RoomSpec.from_type("living", RoomType.LIVING, preferred_direction=Direction.NORTH)
    s_kitchen = RoomSpec.from_type("kitchen", RoomType.KITCHEN)
    s_bath = RoomSpec.from_type("bath", RoomType.BATHROOM, floor_level=0, floor_locked=True)

    # Living placed south (soft direction violation), kitchen adjacent to living,
    # bath separated from kitchen (touching living instead) -> feasible with soft penalty.
    fl = FloorLayout(
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="living",
                room_type=RoomType.LIVING,
                name="Living",
                floor_level=0,
                bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=5.0),
            ),
            PlacedRoom(
                spec_id="kitchen",
                room_type=RoomType.KITCHEN,
                name="Kitchen",
                floor_level=0,
                bounds=Rect(min_x=4.0, min_y=0.0, max_x=7.0, max_y=3.0),
            ),
            PlacedRoom(
                spec_id="bath",
                room_type=RoomType.BATHROOM,
                name="Bath",
                floor_level=0,
                bounds=Rect(min_x=0.0, min_y=5.0, max_x=2.0, max_y=7.0),
            ),
        ],
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[s_living, s_kitchen, s_bath],
        adjacencies=[
            AdjacencyConstraint(room_a_id="living", room_b_id="kitchen", priority=ConstraintPriority.HARD, min_shared_edge_m=1.0),
            AdjacencyConstraint(room_a_id="kitchen", room_b_id="bath", priority=ConstraintPriority.SOFT, weight=2.5),
        ],
        separations=[
            SeparationConstraint(room_a_id="kitchen", room_b_id="bath", priority=ConstraintPriority.HARD, min_distance_m=1.0),
        ],
        direction_preferences=[
            DirectionPreferenceConstraint(room_id="living", direction=Direction.NORTH, priority=ConstraintPriority.SOFT, weight=4.0),
        ],
        exterior_walls=[
            ExteriorWallConstraint(room_id="living", min_exposed_length_m=3.0, priority=ConstraintPriority.HARD),
        ],
        connectivity=ConnectivityConstraint(root_room_id="living", priority=ConstraintPriority.HARD),
    )

    ev = evaluate_floor_layout(fl, cs)
    assert ev.is_feasible is True
    assert ev.hard_violations == []
    soft_kinds = {v.kind for v in ev.soft_violations}
    assert soft_kinds == {ConstraintKind.ADJACENCY, ConstraintKind.DIRECTION_PREFERENCE}
    assert ev.total_penalty > 2.5


def test_invariants_catch_overlap_outside_boundary_floor_mismatch_and_invalid_geometry() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=6.0, max_y=6.0)
    r_overlap_a = PlacedRoom(
        spec_id="ra",
        room_type=RoomType.LIVING,
        name="A",
        floor_level=0,
        bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0),
    )
    r_overlap_b = PlacedRoom(
        spec_id="rb",
        room_type=RoomType.BEDROOM,
        name="B",
        floor_level=1,  # floor mismatch
        bounds=Rect(min_x=3.0, min_y=0.0, max_x=7.0, max_y=4.0),  # overlaps A and exits boundary
    )
    r_bad_geom = PlacedRoom.model_construct(
        spec_id="rbad",
        room_type=RoomType.OTHER,
        name="Bad",
        floor_level=0,
        floor_id=None,
        bounds=Rect.model_construct(min_x=5.0, min_y=5.0, max_x=4.0, max_y=4.0),
        rotation_deg=0,
        wall_ids=(),
        properties={},
    )
    fl = FloorLayout(level=0, boundary=boundary, rooms=[r_overlap_a, r_overlap_b, r_bad_geom])
    # r_bad_geom raises in rect_to_polygon; verify standalone overlap + boundary + floor mismatch first.
    fl_valid_polys = FloorLayout(level=0, boundary=boundary, rooms=[r_overlap_a, r_overlap_b])
    violations = check_layout_invariants(fl_valid_polys)
    kinds = {v.kind for v in violations}
    assert ConstraintKind.NO_OVERLAP in kinds
    assert ConstraintKind.BOUNDARY_CONTAINMENT in kinds
    assert ConstraintKind.FLOOR_ASSIGNMENT in kinds

    with pytest.raises(ValueError):
        check_layout_invariants(fl)


def test_evaluate_connectivity_and_separation_and_area_dimension_violations() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=12.0, max_y=12.0)
    s1 = RoomSpec.from_type("r1", RoomType.BEDROOM)
    s2 = RoomSpec.from_type("r2", RoomType.BATHROOM)
    # r1 too small & wrong aspect; r2 disconnected from r1
    fl = FloorLayout(
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="r1",
                room_type=RoomType.BEDROOM,
                name="R1",
                floor_level=0,
                bounds=Rect(min_x=0.0, min_y=0.0, max_x=1.5, max_y=5.0),
            ),
            PlacedRoom(
                spec_id="r2",
                room_type=RoomType.BATHROOM,
                name="R2",
                floor_level=0,
                bounds=Rect(min_x=6.0, min_y=6.0, max_x=8.0, max_y=8.0),
            ),
        ],
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[s1, s2],
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    ev = evaluate_floor_layout(fl, cs)
    assert not ev.is_feasible
    kinds = {v.kind for v in ev.hard_violations}
    assert ConstraintKind.AREA_BOUNDS in kinds
    assert ConstraintKind.DIMENSION_BOUNDS in kinds
    assert ConstraintKind.ASPECT_RATIO in kinds
    assert ConstraintKind.CONNECTIVITY in kinds


def test_evaluate_building_layout_detects_cross_floor_duplicate_and_floor_restriction() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)
    s1 = RoomSpec.from_type("r1", RoomType.LIVING, floor_level=0, floor_locked=True)
    fl0 = FloorLayout(
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="r1",
                room_type=RoomType.LIVING,
                name="L0",
                floor_level=0,
                bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=5.0),
            )
        ],
    )
    fl1 = FloorLayout(
        level=1,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="r1",
                room_type=RoomType.LIVING,
                name="L1",
                floor_level=1,
                bounds=Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=5.0),
            )
        ],
    )
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=[s1],
        floor_restrictions=[
            FloorRestrictionConstraint(room_id="r1", allowed_levels=(0,), priority=ConstraintPriority.HARD)
        ],
    )
    ev = evaluate_building_layout([fl0, fl1], cs)
    assert not ev.is_feasible
    kinds = {v.kind for v in ev.hard_violations}
    assert ConstraintKind.GEOMETRY_VALIDITY in kinds
    assert ConstraintKind.FLOOR_ASSIGNMENT in kinds


def test_rotated_placed_room_checks_local_dimensions() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=10.0, max_y=10.0)
    spec = RoomSpec.from_type(
        "st",
        RoomType.STAIRCASE,
        area=AreaRange(min_m2=3.0, max_m2=10.0),
        width=DimensionRange(min_m=1.2, max_m=1.5),
        length=DimensionRange(min_m=3.0, max_m=4.0),
        max_aspect_ratio=3.5,
    )
    # Placed horizontally (3.2 x 1.2) with rotation_deg=90 -> local width=1.2, length=3.2
    fl_ok = FloorLayout(
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="st",
                room_type=RoomType.STAIRCASE,
                name="Stair",
                floor_level=0,
                bounds=Rect(min_x=0.0, min_y=0.0, max_x=3.2, max_y=1.2),
                rotation_deg=90,
            )
        ],
    )
    cs = LayoutConstraintSet(boundary=boundary, room_specs=[spec])
    assert evaluate_floor_layout(fl_ok, cs).is_feasible is True

    # Same bounds with rotation_deg=0 -> local width=3.2 (violates [1.2, 1.5])
    fl_bad = fl_ok.model_copy(
        update={
            "rooms": [fl_ok.rooms[0].model_copy(update={"rotation_deg": 0})]
        }
    )
    ev_bad = evaluate_floor_layout(fl_bad, cs)
    assert not ev_bad.is_feasible
    assert any(v.kind == ConstraintKind.DIMENSION_BOUNDS for v in ev_bad.hard_violations)


# --- Requirements bridge & integration with walls / stairs / validation ---


def test_expand_requirements_and_build_constraints() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=9.0, length_m=12.0, facing=Direction.NORTH),
        floors=2,
        rooms=[
            RoomRequirement(type=RoomType.LIVING, count=1, floor=0, preferred_direction=Direction.NORTH),
            RoomRequirement(type=RoomType.BEDROOM, count=2, preferred_area_m2=16.0),
            RoomRequirement(type=RoomType.KITCHEN, count=1, floor=0, preferred_area_m2=250.0),
        ],
        adjacency_preferences=[
            AdjacencyPreference(room_a=RoomType.LIVING, room_b=RoomType.KITCHEN, required=True),
            AdjacencyPreference(room_a=RoomType.LIVING, room_b=RoomType.BEDROOM, required=False),
        ],
    )
    specs = expand_requirements_to_room_specs(req)
    assert len(specs) == 4
    assert [s.id for s in specs] == ["room_001", "room_002", "room_003", "room_004"]
    assert specs[3].area.target_m2 == pytest.approx(250.0)
    assert specs[3].width.max_m is not None and specs[3].length.max_m is not None
    assert specs[3].width.max_m * specs[3].length.max_m >= 250.0 - 1e-6

    boundary = Rect(min_x=1.0, min_y=1.0, max_x=8.0, max_y=11.0)
    _, cs = build_constraints_from_requirements(req, boundary)
    assert len(cs.floor_specs) == 2
    assert any(a.priority == ConstraintPriority.HARD for a in cs.adjacencies)
    assert any(a.priority == ConstraintPriority.SOFT for a in cs.adjacencies)
    assert len(cs.floor_restrictions) == 2
    assert len(cs.direction_preferences) == 1


def test_integration_with_two_storey_house_walls_and_stairs() -> None:
    raw = _load_fixture("two_storey_house.json")
    bld = Building.model_validate(raw)
    assert validate_building(bld).is_valid is True

    boundary = bld.plot.buildable_area
    floor_0 = bld.floors[0]
    floor_1 = bld.floors[1]

    placed_0 = [
        PlacedRoom.from_schema_room(r, floor_level=0, floor_id=floor_0.id) for r in floor_0.rooms
    ]
    placed_1 = [
        PlacedRoom.from_schema_room(r, floor_level=1, floor_id=floor_1.id) for r in floor_1.rooms
    ]
    fl0 = FloorLayout(floor_id=floor_0.id, level=0, boundary=boundary, rooms=placed_0)
    fl1 = FloorLayout(floor_id=floor_1.id, level=1, boundary=boundary, rooms=placed_1)

    # Wall alignment check passes on actual fixture walls and detects stale wall_ids.
    assert check_layout_invariants(fl0, walls=floor_0.walls) == []
    fl0_stale = fl0.model_copy(
        update={"rooms": [placed_0[0].model_copy(update={"wall_ids": ()}), *placed_0[1:]]}
    )
    assert any(v.kind == ConstraintKind.WALL_ALIGNMENT for v in check_layout_invariants(fl0_stale, walls=floor_0.walls))

    # Schema rooms exported from FloorLayout work seamlessly with extract_atomic_walls().
    extracted_walls, _ = extract_atomic_walls(fl0.to_schema_rooms(), boundary)
    assert len(extracted_walls) == len(floor_0.walls)

    # Staircase rooms exported from FloorLayouts work seamlessly with place_stair_between_floors().
    stair = place_stair_between_floors(
        floor_0.model_copy(update={"stairs": []}),
        floor_1,
        fl0.room_by_id("room_003").to_schema_room(),  # type: ignore[union-attr]
        fl1.room_by_id("room_007").to_schema_room(),  # type: ignore[union-attr]
        stair_id="stair_test",
        width_m=1.2,
        run_m=3.2,
    )
    assert stair is not None

    # Default planning profiles catch the fixture's oversized 4x5 m bathrooms.
    default_specs = [
        RoomSpec.from_type(r.spec_id, r.room_type, name=r.name, floor_level=r.floor_level)
        for r in (*placed_0, *placed_1)
    ]
    default_cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=default_specs,
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    ev_default = evaluate_building_layout(
        [fl0, fl1], default_cs, walls_by_level={0: floor_0.walls, 1: floor_1.walls}
    )
    assert not ev_default.is_feasible
    assert {v.kind for v in ev_default.hard_violations}.issuperset(
        {ConstraintKind.AREA_BOUNDS, ConstraintKind.DIMENSION_BOUNDS}
    )

    # Specs matching the fixture's 4x5 m quadrants pass cleanly with zero violations.
    specs = [
        RoomSpec.from_type(
            r.spec_id,
            r.room_type,
            name=r.name,
            floor_level=r.floor_level,
            area=AreaRange(min_m2=15.0, max_m2=25.0),
            width=DimensionRange(min_m=3.0, max_m=5.0),
            length=DimensionRange(min_m=4.0, max_m=6.0),
        )
        for r in (*placed_0, *placed_1)
    ]
    cs = LayoutConstraintSet(
        boundary=boundary,
        room_specs=specs,
        connectivity=ConnectivityConstraint(priority=ConstraintPriority.HARD),
    )
    ev = evaluate_building_layout([fl0, fl1], cs, walls_by_level={0: floor_0.walls, 1: floor_1.walls})
    assert ev.is_feasible is True
    assert ev.hard_violations == []
    assert ev.soft_violations == []


def test_wall_alignment_detects_unknown_room_in_wall() -> None:
    boundary = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0)
    r = PlacedRoom(
        spec_id="r1",
        room_type=RoomType.LIVING,
        name="Living",
        floor_level=0,
        bounds=boundary,
        wall_ids=("w1",),
    )
    fl = FloorLayout(level=0, boundary=boundary, rooms=[r])
    w = Wall(
        id="w1",
        start=Point2D(x=0.0, y=0.0),
        end=Point2D(x=4.0, y=0.0),
        thickness_m=0.23,
        kind=WallKind.EXTERIOR,
        room_ids=["r1", "ghost"],
        opening_ids=[],
    )
    violations = check_layout_invariants(fl, walls=[w])
    assert any(v.kind == ConstraintKind.WALL_ALIGNMENT for v in violations)
