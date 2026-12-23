"""Tests for Planova validation geometry helpers and structured rules.

SCHEMA.md rule -> test mapping:
- Rule 1 (unique IDs): test_rule_1_duplicate_id_reported
- Rule 2 (rooms inside buildable area): test_rule_2_room_outside_buildable_area
- Rule 3 (no overlapping rooms on same floor): test_rule_3_overlapping_rooms_and_touching_allowed
- Rule 4 (axis-aligned walls, positive length/thickness): test_rule_4_invalid_wall_isolated
- Rule 5 (openings reference wall & fit inside length): test_rule_5_opening_missing_wall_and_off_wall
- Rule 6 (no overlapping openings on same wall): test_rule_6_overlapping_openings
- Rule 7 (every room has a door & reachable from entrance): test_rule_7_no_door_and_unreachable_room
- Rule 8 (furniture inside room, no collision, no door blocking): test_rule_8_furniture_issues
- Rule 9 (stairs connect valid floors, staircase rooms & footprints): test_rule_9_stair_issues

Known limitations documented here (not changed by test-only follow-up):
- ``door.opens_into_room_id`` checks membership in ``wall.room_ids`` rather than
  verifying the door segment physically touches that room.
- Unsplit-wall T-junction door reachability: on an unsplit multi-room wall, a
  door spanning a T-junction corner on the same side of the wall can touch two
  adjacent rooms parallel to their shared edge and falsely mark them connected
  in ``check_reachability()``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import box

from planova.schema import (
    DOOR_CLEARANCE_M,
    EPS,
    Building,
    Door,
    DoorSwing,
    Furniture,
    Light,
    LightType,
    Plot,
    Point2D,
    Room,
    RoomType,
    Setbacks,
    Size3D,
    Stair,
    StairShape,
    Wall,
    WallKind,
    Window,
)
from planova.validation import (
    IssueCode,
    Severity,
    validate_building,
    validate_building_dict,
)
from planova.validation.invariants import run_building_invariants
from planova.validation.geometry import (
    DEFAULT_DOOR_CLEARANCE_M,
    DEFAULT_EPS,
    door_clearance_rect,
    furniture_footprint,
    is_axis_aligned_segment,
    opening_segment_endpoints,
    point_in_polygon,
    polygon_covers,
    polygons_overlap,
    segment_touches_polygon_boundary,
    signed_area,
    snap_to_grid,
    stair_footprint,
    wall_length,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
VALID_FIXTURES = [
    "1bhk_single_floor.json",
    "3bhk_single_floor.json",
    "two_storey_house.json",
]


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _load_building(name: str) -> Building:
    return Building.model_validate(_load_fixture(name))


# --- Geometry helper tests ---


def test_snap_to_grid_and_invalid_grid() -> None:
    assert snap_to_grid(1.23) == pytest.approx(1.25)
    assert snap_to_grid(1.22) == pytest.approx(1.20)
    assert snap_to_grid(2.0, 0.25) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="positive"):
        snap_to_grid(1.0, 0.0)


def test_signed_area_ccw_and_cw() -> None:
    ccw = [Point2D(x=0, y=0), Point2D(x=4, y=0), Point2D(x=4, y=3), Point2D(x=0, y=3)]
    assert signed_area(ccw) == pytest.approx(12.0)
    assert signed_area(list(reversed(ccw))) == pytest.approx(-12.0)


def test_polygons_overlap_and_boundary_touch_semantics() -> None:
    a = box(0, 0, 4, 4)
    touching = box(4, 0, 8, 4)
    corner = box(4, 4, 6, 6)
    overlapping = box(3.99, 0, 8, 4)
    tiny_overlap = box(4 - EPS * 0.1, 0, 8, 4)

    assert not polygons_overlap(a, touching)
    assert not polygons_overlap(a, corner)
    assert not polygons_overlap(a, tiny_overlap)
    assert polygons_overlap(a, overlapping)


def test_polygon_covers_and_point_in_polygon_with_eps() -> None:
    outer = box(0, 0, 4, 4)
    assert polygon_covers(outer, box(0, 0, 4, 4))
    assert polygon_covers(outer, box(-EPS * 0.5, 0, 4, 4))
    assert not polygon_covers(outer, box(-0.01, 0, 4, 4))
    assert point_in_polygon(Point2D(x=0, y=2), outer)
    assert not point_in_polygon(Point2D(x=4.01, y=2), outer)


def test_axis_aligned_and_wall_length() -> None:
    assert wall_length(Point2D(x=1, y=1), Point2D(x=4, y=5)) == pytest.approx(5.0)
    assert is_axis_aligned_segment(Point2D(x=0, y=0), Point2D(x=3, y=0))
    assert is_axis_aligned_segment(Point2D(x=0, y=0), Point2D(x=0, y=3))
    assert not is_axis_aligned_segment(Point2D(x=0, y=0), Point2D(x=0, y=0))
    assert not is_axis_aligned_segment(Point2D(x=0, y=0), Point2D(x=1, y=1))


def test_segment_touches_polygon_boundary_ignores_corner_touch() -> None:
    poly = [Point2D(x=1, y=1), Point2D(x=5, y=1), Point2D(x=5, y=5), Point2D(x=1, y=5)]
    assert segment_touches_polygon_boundary(Point2D(x=2, y=1), Point2D(x=6, y=1), poly)
    assert segment_touches_polygon_boundary(Point2D(x=5, y=1), Point2D(x=5, y=5), poly)
    assert not segment_touches_polygon_boundary(Point2D(x=5, y=5), Point2D(x=9, y=5), poly)
    assert not segment_touches_polygon_boundary(Point2D(x=1, y=2), Point2D(x=5, y=2), poly)
    assert not segment_touches_polygon_boundary(Point2D(x=1, y=1), Point2D(x=2, y=2), poly)


def test_furniture_and_stair_footprints_rotation() -> None:
    size = Size3D(width_m=2.0, depth_m=1.0, height_m=0.8)
    fp0 = furniture_footprint(Point2D(x=3, y=3), size, 0)
    fp90 = furniture_footprint(Point2D(x=3, y=3), size, 90)
    assert fp0.bounds == pytest.approx((2.0, 2.5, 4.0, 3.5))
    assert fp90.bounds == pytest.approx((2.5, 2.0, 3.5, 4.0))

    st0 = stair_footprint(Point2D(x=1, y=2), width_m=1.2, run_m=3.0, rotation_deg=0)
    st270 = stair_footprint(Point2D(x=1, y=2), width_m=1.2, run_m=3.0, rotation_deg=270)
    assert st0.bounds == pytest.approx((1.0, 2.0, 2.2, 5.0))
    assert st270.bounds == pytest.approx((1.0, 2.0, 4.0, 3.2))


def test_door_clearance_rect_normal_and_zero_length() -> None:
    room = box(1, 1, 5, 5)
    rect = door_clearance_rect(
        Point2D(x=1, y=1),
        Point2D(x=5, y=1),
        offset_m=2.0,
        width_m=1.0,
        room_poly=room,
    )
    assert rect is not None
    assert rect.bounds == pytest.approx((2.5, 1.0, 3.5, 1.0 + DOOR_CLEARANCE_M))
    assert door_clearance_rect(
        Point2D(x=1, y=1),
        Point2D(x=1, y=1),
        offset_m=0.0,
        width_m=1.0,
        room_poly=room,
    ) is None


# --- Valid fixture & SCHEMA_INVALID / warning semantics ---


@pytest.mark.parametrize("fixture_name", VALID_FIXTURES)
def test_valid_fixtures_pass_validation_report(fixture_name: str) -> None:
    report = validate_building(_load_building(fixture_name))
    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []


def test_validate_building_dict_returns_schema_invalid_issue() -> None:
    raw = _load_fixture("invalid_negative_dimension.json")
    report = validate_building_dict(raw)
    assert report.is_valid is False
    assert len(report.errors) == 1
    assert report.errors[0].code == IssueCode.SCHEMA_INVALID
    assert "plot.width_m" in report.errors[0].message


def test_warnings_do_not_affect_is_valid() -> None:
    bld = _load_building("two_storey_house.json")
    # Trigger stair rise warning, wall kind warning, and light outside room warning.
    bld.floors[0].stairs[0] = bld.floors[0].stairs[0].model_copy(update={"rise_m": 2.5})
    bld.floors[0].rooms[0].lights.append(
        Light(id="light_out", type=LightType.CEILING, position=Point2D(x=9.5, y=9.5), intensity=1.0)
    )
    # Flip a non-entrance exterior wall (wall_002) to interior to trigger only a warning.
    bld.floors[0].walls[1] = bld.floors[0].walls[1].model_copy(update={"kind": WallKind.INTERIOR})

    report = validate_building(bld)
    assert report.is_valid is True
    assert report.errors == []
    codes = {w.code for w in report.warnings}
    assert IssueCode.STAIR_RISE_MISMATCH in codes
    assert IssueCode.LIGHT_OUTSIDE_ROOM in codes
    assert IssueCode.WALL_KIND_MISMATCH in codes


# --- Explicit SCHEMA.md Rules 1-9 mapping ---


def test_rule_1_duplicate_id_reported() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].windows[0] = bld.floors[0].windows[0].model_copy(update={"id": "door_001"})
    report = validate_building(bld)
    assert not report.is_valid
    assert any(i.code == IssueCode.DUPLICATE_ID and "door_001" in i.entity_ids for i in report.errors)


def test_rule_2_room_outside_buildable_area() -> None:
    bld = _load_building("1bhk_single_floor.json")
    plot = bld.plot.model_copy(update={"setbacks_m": bld.plot.setbacks_m.model_copy(update={"left": 2.0})})
    bld = bld.model_copy(update={"plot": plot})
    report = validate_building(bld)
    assert not report.is_valid
    assert any(i.code == IssueCode.ROOM_OUTSIDE_PLOT for i in report.errors)


def test_rule_3_overlapping_rooms_and_touching_allowed() -> None:
    raw = _load_fixture("invalid_overlapping_rooms.json")
    # Construct unvalidated to test validate_building directly.
    bld = Building.model_validate(_load_fixture("1bhk_single_floor.json"))
    room_a = bld.floors[0].rooms[0]
    room_b = bld.floors[0].rooms[1]
    room_b_shifted = room_b.model_copy(
        update={
            "polygon": [
                Point2D(x=4.0, y=1.0),
                Point2D(x=9.0, y=1.0),
                Point2D(x=9.0, y=5.0),
                Point2D(x=4.0, y=5.0),
            ]
        }
    )
    bld.floors[0] = bld.floors[0].model_copy(update={"rooms": [room_a, room_b_shifted, *bld.floors[0].rooms[2:]]})
    report = validate_building(bld)
    assert any(
        i.code == IssueCode.ROOM_OVERLAP and set(i.entity_ids) == {"room_001", "room_002"}
        for i in report.errors
    )
    # Also confirm invalid fixture is rejected via validate_building_dict.
    dict_report = validate_building_dict(raw)
    assert not dict_report.is_valid
    assert dict_report.errors[0].code == IssueCode.SCHEMA_INVALID


def test_rule_4_invalid_wall_isolated() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bad_wall = Wall.model_construct(
        id="wall_bad",
        start=Point2D(x=1.0, y=1.0),
        end=Point2D(x=2.0, y=2.0),
        thickness_m=0.115,
        kind=WallKind.INTERIOR,
        room_ids=[],
        opening_ids=[],
    )
    # Add a second unrelated issue to prove fault isolation continues validating other entities.
    bld.floors[0].walls.append(bad_wall)
    bld.floors[0].doors[0] = bld.floors[0].doors[0].model_copy(update={"offset_m": 9.0})
    report = validate_building(bld)
    codes = {i.code for i in report.errors}
    assert IssueCode.WALL_INVALID in codes
    assert IssueCode.OPENING_OFF_WALL in codes


def test_rule_5_opening_missing_wall_and_off_wall() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].doors.append(
        Door.model_construct(
            id="door_missing",
            wall_id="wall_999",
            offset_m=1.0,
            width_m=0.9,
            height_m=2.1,
            swing=DoorSwing.LEFT,
            opens_into_room_id=None,
        )
    )
    bld.floors[0].windows[0] = bld.floors[0].windows[0].model_copy(update={"offset_m": 5.0})
    report = validate_building(bld)
    off_wall = [i for i in report.errors if i.code == IssueCode.OPENING_OFF_WALL]
    assert len(off_wall) == 2
    assert any("door_missing" in i.entity_ids for i in off_wall)
    assert any("win_001" in i.entity_ids for i in off_wall)


def test_rule_6_overlapping_openings() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].windows.append(
        Window(
            id="win_overlap",
            wall_id="wall_001",
            offset_m=2.2,
            width_m=1.0,
            height_m=1.2,
            sill_height_m=0.9,
        )
    )
    bld.floors[0].walls[0].opening_ids.append("win_overlap")
    report = validate_building(bld)
    assert any(i.code == IssueCode.OPENING_OVERLAP for i in report.errors)


def test_rule_7_no_door_and_unreachable_room() -> None:
    bld = _load_building("two_storey_house.json")
    bld.floors[0].stairs = []
    # Also remove door_004 so room_004 has no door on ground floor.
    bld.floors[0].doors = [d for d in bld.floors[0].doors if d.id != "door_004"]
    for wall in bld.floors[0].walls:
        if wall.id == "wall_010":
            wall.opening_ids = []

    report = validate_building(bld)
    codes_by_entity = {(i.code, i.entity_ids[0]) for i in report.errors if i.entity_ids}
    assert (IssueCode.ROOM_NO_DOOR, "room_004") in codes_by_entity
    assert (IssueCode.UNREACHABLE_ROOM, "room_005") in codes_by_entity
    assert (IssueCode.UNREACHABLE_ROOM, "room_007") in codes_by_entity


def test_rule_8_furniture_issues() -> None:
    bld = _load_building("1bhk_single_floor.json")
    room = bld.floors[0].rooms[0]
    room.furniture[0] = room.furniture[0].model_copy(update={"position": Point2D(x=3.0, y=2.2)})
    room.furniture.append(
        Furniture(
            id="furn_bad",
            catalog_id="chair",
            room_id="room_002",
            position=Point2D(x=1.1, y=3.3),
            elevation_m=0.0,
            rotation_deg=0,
            size_m=Size3D(width_m=0.6, depth_m=0.6, height_m=3.5),
        )
    )
    report = validate_building(bld)
    codes = {i.code for i in report.errors}
    assert IssueCode.DOOR_BLOCKED in codes
    assert IssueCode.FURNITURE_OUTSIDE_ROOM in codes
    assert IssueCode.FURNITURE_ROOM_MISMATCH in codes
    assert IssueCode.FURNITURE_HEIGHT in codes


def test_rule_9_stair_issues() -> None:
    bld = _load_building("two_storey_house.json")
    bld.floors[0].stairs[0] = bld.floors[0].stairs[0].model_copy(
        update={"position": Point2D(x=4.2, y=6.5)}
    )
    bld.floors[1].rooms[2] = bld.floors[1].rooms[2].model_copy(update={"type": RoomType.HALL})
    report = validate_building(bld)
    stair_errors = [i for i in report.errors if i.code == IssueCode.STAIR_INVALID]
    assert len(stair_errors) >= 2
    assert any("staircase" in i.message for i in stair_errors)
    assert any("footprint lies outside" in i.message for i in stair_errors)


def test_multi_error_collection_in_single_report() -> None:
    """validate_building must collect unrelated errors across rules in one pass."""
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].walls[0].opening_ids = []  # REF_MISMATCH
    bld.floors[0].rooms[0].furniture[0] = bld.floors[0].rooms[0].furniture[0].model_copy(
        update={"position": Point2D(x=3.0, y=2.2)}
    )  # DOOR_BLOCKED
    bld.floors[0].rooms[0].floor_material_id = "mat_missing"  # MATERIAL_MISSING

    report = validate_building(bld)
    assert not report.is_valid
    codes = {i.code for i in report.errors}
    assert IssueCode.REF_MISMATCH in codes
    assert IssueCode.DOOR_BLOCKED in codes
    assert IssueCode.MATERIAL_MISSING in codes


def test_geometry_constants_match_schema_common() -> None:
    """Keep geometry fallback defaults aligned with planova.schema.common."""
    assert DEFAULT_EPS == EPS
    assert DEFAULT_DOOR_CLEARANCE_M == DOOR_CLEARANCE_M


def test_opening_segment_and_clearance_edge_cases() -> None:
    seg = opening_segment_endpoints(
        Point2D(x=5, y=1), Point2D(x=1, y=1), offset_m=2.0, width_m=1.0
    )
    assert seg is not None
    assert seg[0] == pytest.approx((3.5, 1.0))
    assert seg[1] == pytest.approx((2.5, 1.0))
    assert opening_segment_endpoints(
        Point2D(x=1, y=1), Point2D(x=1, y=1), offset_m=0.0, width_m=1.0
    ) is None
    assert opening_segment_endpoints(
        Point2D(x=1, y=1), Point2D(x=5, y=1), offset_m=5.0, width_m=1.0
    ) is None

    room = box(1, 1, 5, 5)
    assert door_clearance_rect(
        Point2D(x=1, y=1), Point2D(x=5, y=1), offset_m=5.0, width_m=1.0, room_poly=room
    ) is None
    assert door_clearance_rect(
        Point2D(x=1, y=1), Point2D(x=5, y=1), offset_m=2.0, width_m=0.0, room_poly=room
    ) is None
    assert not segment_touches_polygon_boundary(
        Point2D(x=0, y=0), Point2D(x=4, y=0), [Point2D(x=0, y=0), Point2D(x=4, y=0)]
    )


def test_off_wall_door_does_not_grant_reachability_or_block_furniture() -> None:
    bld = _load_building("1bhk_single_floor.json")
    # Push entrance door off wall_001: must report OPENING_OFF_WALL AND NO_ENTRANCE.
    bld.floors[0].doors[0] = bld.floors[0].doors[0].model_copy(update={"offset_m": 10.0})
    report = validate_building(bld)
    codes = {i.code for i in report.errors}
    assert IssueCode.OPENING_OFF_WALL in codes
    assert IssueCode.NO_ENTRANCE in codes
    assert IssueCode.DOOR_BLOCKED not in codes


def test_reachability_uses_actual_door_segment_not_stale_wall_room_ids() -> None:
    bld = _load_building("1bhk_single_floor.json")
    # Corrupt wall_013.room_ids to drop room_004; door_004 physically still connects room_003/room_004.
    for wall in bld.floors[0].walls:
        if wall.id == "wall_013":
            wall.room_ids = ["room_003"]
    report = validate_building(bld)
    codes = {i.code for i in report.errors}
    assert IssueCode.REF_MISMATCH in codes
    assert IssueCode.ROOM_NO_DOOR not in codes
    assert IssueCode.UNREACHABLE_ROOM not in codes


def test_malformed_entities_do_not_crash_validation() -> None:
    bld = _load_building("two_storey_house.json")
    # Zero buildable area plot via model_construct
    bad_plot = Plot.model_construct(
        width_m=4.0,
        length_m=4.0,
        setbacks_m=Setbacks(front=2.0, back=2.0, left=2.0, right=2.0),
    )
    bld = bld.model_copy(update={"plot": bad_plot})
    # Empty room polygon via model_construct
    bld.floors[0].rooms.append(
        Room.model_construct(
            id="room_empty",
            type=RoomType.OTHER,
            name="Broken",
            polygon=[],
            wall_ids=[],
            floor_material_id=None,
            wall_material_id=None,
            ceiling_material_id=None,
            furniture=[],
            lights=[],
        )
    )
    # Self-loop stair, duplicate stair_room_ids, bad dimensions/rotation via model_construct
    bld.floors[0].stairs.append(
        Stair.model_construct(
            id="stair_self",
            shape=StairShape.STRAIGHT,
            position=Point2D(x=1.5, y=6.5),
            rotation_deg=0,
            width_m=1.2,
            run_m=3.0,
            from_floor_id="floor_00",
            to_floor_id="floor_00",
            stair_room_ids=["room_003", "room_003"],
            rise_m=3.0,
        )
    )
    bld.floors[0].stairs.append(
        Stair.model_construct(
            id="stair_bad_dim",
            shape=StairShape.STRAIGHT,
            position=Point2D(x=1.5, y=6.5),
            rotation_deg=45,
            width_m=0.0,
            run_m=3.0,
            from_floor_id="floor_00",
            to_floor_id="floor_01",
            stair_room_ids=["room_003", "room_007"],
            rise_m=3.0,
        )
    )
    # Invalid furniture rotation via model_construct
    bld.floors[0].rooms[0].furniture.append(
        Furniture.model_construct(
            id="furn_bad_rot",
            catalog_id="chair",
            room_id="room_001",
            position=Point2D(x=2.0, y=2.0),
            elevation_m=0.0,
            rotation_deg=45,
            size_m=Size3D(width_m=0.5, depth_m=0.5, height_m=0.8),
            material_overrides=None,
        )
    )
    report = validate_building(bld)
    assert not report.is_valid
    codes = {i.code for i in report.errors}
    assert IssueCode.SCHEMA_INVALID in codes
    assert IssueCode.STAIR_INVALID in codes
    assert not any(
        w.code == IssueCode.STAIR_RISE_MISMATCH and "stair_self" in w.entity_ids
        for w in report.warnings
    )


# --- Consistency, parity, warning isolation, and rule-specific regression tests ---


def _build_unsplit_three_room_wall_dict() -> dict[str, Any]:
    """Return a valid building with an unsplit wall touching 3 rooms."""
    return {
        "id": "bld_unsplit_3room",
        "name": "Unsplit Three-Room Wall Test",
        "schema_version": "0.1.0",
        "units": "metres",
        "plot": {
            "width_m": 10.0,
            "length_m": 10.0,
            "setbacks_m": {"front": 1.0, "back": 1.0, "left": 1.0, "right": 1.0},
        },
        "materials": [],
        "roof": None,
        "style": "modern",
        "metadata": {},
        "floors": [
            {
                "id": "floor_00",
                "level": 0,
                "elevation_m": 0.0,
                "height_m": 3.0,
                "rooms": [
                    {
                        "id": "room_001",
                        "type": "living",
                        "name": "Living",
                        "polygon": [
                            {"x": 1.0, "y": 1.0},
                            {"x": 9.0, "y": 1.0},
                            {"x": 9.0, "y": 5.0},
                            {"x": 1.0, "y": 5.0},
                        ],
                        "wall_ids": ["wall_s", "wall_e1", "wall_mid", "wall_w1"],
                        "furniture": [],
                        "lights": [],
                    },
                    {
                        "id": "room_002",
                        "type": "bedroom",
                        "name": "Bedroom",
                        "polygon": [
                            {"x": 1.0, "y": 5.0},
                            {"x": 5.0, "y": 5.0},
                            {"x": 5.0, "y": 9.0},
                            {"x": 1.0, "y": 9.0},
                        ],
                        "wall_ids": ["wall_mid", "wall_div", "wall_n1", "wall_w2"],
                        "furniture": [],
                        "lights": [],
                    },
                    {
                        "id": "room_003",
                        "type": "kitchen",
                        "name": "Kitchen",
                        "polygon": [
                            {"x": 5.0, "y": 5.0},
                            {"x": 9.0, "y": 5.0},
                            {"x": 9.0, "y": 9.0},
                            {"x": 5.0, "y": 9.0},
                        ],
                        "wall_ids": ["wall_mid", "wall_e2", "wall_n2", "wall_div"],
                        "furniture": [
                            {
                                "id": "furn_counter",
                                "catalog_id": "counter",
                                "room_id": "room_003",
                                "position": {"x": 5.6, "y": 5.5},
                                "elevation_m": 0.0,
                                "rotation_deg": 0,
                                "size_m": {"width_m": 0.8, "depth_m": 0.6, "height_m": 0.9},
                                "material_overrides": None,
                            }
                        ],
                        "lights": [],
                    },
                ],
                "walls": [
                    {"id": "wall_s", "start": {"x": 1.0, "y": 1.0}, "end": {"x": 9.0, "y": 1.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_001"], "opening_ids": ["door_001"]},
                    {"id": "wall_e1", "start": {"x": 9.0, "y": 1.0}, "end": {"x": 9.0, "y": 5.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_001"], "opening_ids": []},
                    {"id": "wall_e2", "start": {"x": 9.0, "y": 5.0}, "end": {"x": 9.0, "y": 9.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_003"], "opening_ids": []},
                    {"id": "wall_n2", "start": {"x": 5.0, "y": 9.0}, "end": {"x": 9.0, "y": 9.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_003"], "opening_ids": []},
                    {"id": "wall_n1", "start": {"x": 1.0, "y": 9.0}, "end": {"x": 5.0, "y": 9.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_002"], "opening_ids": []},
                    {"id": "wall_w2", "start": {"x": 1.0, "y": 5.0}, "end": {"x": 1.0, "y": 9.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_002"], "opening_ids": []},
                    {"id": "wall_w1", "start": {"x": 1.0, "y": 1.0}, "end": {"x": 1.0, "y": 5.0}, "thickness_m": 0.23, "kind": "exterior", "room_ids": ["room_001"], "opening_ids": []},
                    {"id": "wall_mid", "start": {"x": 1.0, "y": 5.0}, "end": {"x": 9.0, "y": 5.0}, "thickness_m": 0.115, "kind": "interior", "room_ids": ["room_001", "room_002", "room_003"], "opening_ids": ["door_002", "door_003"]},
                    {"id": "wall_div", "start": {"x": 5.0, "y": 5.0}, "end": {"x": 5.0, "y": 9.0}, "thickness_m": 0.115, "kind": "interior", "room_ids": ["room_002", "room_003"], "opening_ids": []},
                ],
                "doors": [
                    {"id": "door_001", "wall_id": "wall_s", "offset_m": 4.0, "width_m": 1.0, "height_m": 2.1, "swing": "left", "opens_into_room_id": "room_001"},
                    {"id": "door_002", "wall_id": "wall_mid", "offset_m": 2.0, "width_m": 0.9, "height_m": 2.1, "swing": "left", "opens_into_room_id": "room_002"},
                    {"id": "door_003", "wall_id": "wall_mid", "offset_m": 6.0, "width_m": 0.9, "height_m": 2.1, "swing": "right", "opens_into_room_id": "room_003"},
                ],
                "windows": [],
                "stairs": [],
            }
        ],
    }


def test_unsplit_three_room_wall_reachability_and_opens_into_consistency() -> None:
    """Verify 3-room unsplit-wall reachability parity and preserved opens_into_room_id behavior.

    Both ``Building.model_validate()`` and ``validate_building()`` accept a
    valid 3-room unsplit wall whose doors physically connect the intended rooms,
    and both preserve the existing ``opens_into_room_id`` check (membership in
    ``wall.room_ids`` rather than door-segment touch).

    Note: ``furn_counter`` in ``room_003`` sits outside ``door_002``'s x-range
    (``[2.55, 3.45]``), so this test does NOT exercise a phantom furniture-
    clearance overlap case between disjoint rectangular rooms.
    """
    raw = _build_unsplit_three_room_wall_dict()
    bld = Building.model_validate(raw)
    report = validate_building(bld)
    assert report.is_valid is True
    assert report.errors == []

    # Preserved opens_into_room_id behavior: room_003 is on wall_mid.room_ids
    # even though door_002's segment physically touches room_001 and room_002 only.
    raw_preserved = json.loads(json.dumps(raw))
    raw_preserved["floors"][0]["doors"][1]["opens_into_room_id"] = "room_003"
    bld_preserved = Building.model_validate(raw_preserved)
    assert validate_building(bld_preserved).is_valid is True


def test_run_building_invariants_fail_fast_skips_warnings_and_stops_at_first_error() -> None:
    """fail_fast=True must skip preceding warnings and stop at the first ERROR."""
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][1]["elevation_m"] = 0.0  # Preceding warning: FLOOR_ORDER
    raw["floors"][0]["stairs"][0]["rise_m"] = 2.5  # Warning: STAIR_RISE_MISMATCH
    raw["floors"][0]["walls"][1]["kind"] = "interior"  # Warning: WALL_KIND_MISMATCH
    raw["floors"][0]["rooms"][0]["lights"].append(
        {
            "id": "light_warn",
            "type": "ceiling",
            "position": {"x": 9.8, "y": 9.8},
            "intensity": 1.0,
            "colour": "#FFFFFF",
        }
    )  # Warning: LIGHT_OUTSIDE_ROOM

    bld = Building.model_validate(raw)
    # Inject multiple errors after the FLOOR_ORDER warning.
    bld.floors[0].windows[0] = bld.floors[0].windows[0].model_copy(update={"id": "door_001"})
    bld.floors[0].doors[0] = bld.floors[0].doors[0].model_copy(update={"offset_m": 9.0})

    fast_issues = run_building_invariants(bld, fail_fast=True)
    assert len(fast_issues) == 1
    assert fast_issues[0].severity == Severity.ERROR
    assert fast_issues[0].code == IssueCode.DUPLICATE_ID

    full_issues = run_building_invariants(bld, fail_fast=False)
    full_warning_codes = {i.code for i in full_issues if i.severity == Severity.WARNING}
    full_error_codes = {i.code for i in full_issues if i.severity == Severity.ERROR}
    assert full_warning_codes == {
        IssueCode.FLOOR_ORDER,
        IssueCode.STAIR_RISE_MISMATCH,
        IssueCode.LIGHT_OUTSIDE_ROOM,
        IssueCode.WALL_KIND_MISMATCH,
    }
    assert {
        IssueCode.DUPLICATE_ID,
        IssueCode.OPENING_OFF_WALL,
        IssueCode.NO_ENTRANCE,
    }.issubset(full_error_codes)


def test_all_four_warnings_isolated_from_model_validate() -> None:
    """All four warning categories must appear in ValidationReport and never reject model_validate()."""
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][1]["elevation_m"] = 0.0  # FLOOR_ORDER warning (not > floor_00)
    raw["floors"][0]["stairs"][0]["rise_m"] = 2.5  # STAIR_RISE_MISMATCH warning
    raw["floors"][0]["rooms"][0]["lights"].append(
        {
            "id": "light_warn",
            "type": "ceiling",
            "position": {"x": 9.8, "y": 9.8},
            "intensity": 1.0,
            "colour": "#FFFFFF",
        }
    )  # LIGHT_OUTSIDE_ROOM warning
    raw["floors"][0]["walls"][1]["kind"] = "interior"  # WALL_KIND_MISMATCH warning

    bld = Building.model_validate(raw)
    report = validate_building(bld)
    assert report.is_valid is True
    assert report.errors == []
    codes = {w.code for w in report.warnings}
    assert codes == {
        IssueCode.FLOOR_ORDER,
        IssueCode.STAIR_RISE_MISMATCH,
        IssueCode.LIGHT_OUTSIDE_ROOM,
        IssueCode.WALL_KIND_MISMATCH,
    }


def test_floor_order_level_validation() -> None:
    bld = _load_building("two_storey_house.json")
    bld_no_zero = bld.model_copy(
        update={
            "floors": [
                bld.floors[0].model_copy(update={"level": 1}),
                bld.floors[1].model_copy(update={"level": 2}),
            ]
        }
    )
    assert any(i.code == IssueCode.FLOOR_ORDER for i in validate_building(bld_no_zero).errors)

    bld_unsorted = bld.model_copy(update={"floors": [bld.floors[1], bld.floors[0]]})
    assert any(i.code == IssueCode.FLOOR_ORDER for i in validate_building(bld_unsorted).errors)

    bld_dup = bld.model_copy(
        update={
            "floors": [
                bld.floors[0],
                bld.floors[1].model_copy(update={"level": 0}),
            ]
        }
    )
    assert any(i.code == IssueCode.FLOOR_ORDER for i in validate_building(bld_dup).errors)


def test_no_entrance_error() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].doors = [d for d in bld.floors[0].doors if d.id != "door_001"]
    for wall in bld.floors[0].walls:
        if wall.id == "wall_001":
            wall.opening_ids = []
    report = validate_building(bld)
    assert any(i.code == IssueCode.NO_ENTRANCE for i in report.errors)


def test_opening_height_errors() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].doors[0] = bld.floors[0].doors[0].model_copy(update={"height_m": 3.5})
    bld.floors[0].windows[0] = bld.floors[0].windows[0].model_copy(
        update={"sill_height_m": 2.0, "height_m": 1.5}
    )
    report = validate_building(bld)
    height_errors = [i for i in report.errors if i.code == IssueCode.OPENING_HEIGHT]
    assert len(height_errors) == 2
    assert any("door_001" in i.entity_ids for i in height_errors)
    assert any("win_001" in i.entity_ids for i in height_errors)


def test_stair_from_floor_mismatch_error() -> None:
    bld = _load_building("two_storey_house.json")
    bld.floors[0].stairs[0] = bld.floors[0].stairs[0].model_copy(
        update={"from_floor_id": "floor_99"}
    )
    report = validate_building(bld)
    assert any(
        i.code == IssueCode.STAIR_INVALID and "from_floor_id" in i.message
        for i in report.errors
    )


def test_door_opens_into_room_ref_mismatch() -> None:
    bld = _load_building("1bhk_single_floor.json")
    bld.floors[0].doors[0] = bld.floors[0].doors[0].model_copy(
        update={"opens_into_room_id": "room_004"}
    )
    report = validate_building(bld)
    assert any(
        i.code == IssueCode.REF_MISMATCH and "opens_into_room_id" in i.message
        for i in report.errors
    )


def test_room_no_door_when_only_door_is_off_wall() -> None:
    bld = _load_building("1bhk_single_floor.json")
    # door_004 is room_004's only door; moving it off wall_013 must report ROOM_NO_DOOR.
    bld.floors[0].doors[3] = bld.floors[0].doors[3].model_copy(update={"offset_m": 9.0})
    report = validate_building(bld)
    codes_by_entity = {(i.code, i.entity_ids[0]) for i in report.errors if i.entity_ids}
    assert (IssueCode.OPENING_OFF_WALL, "door_004") in codes_by_entity
    assert (IssueCode.ROOM_NO_DOOR, "room_004") in codes_by_entity


