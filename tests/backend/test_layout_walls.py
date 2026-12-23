"""Tests for Planova atomic wall extraction (Step 3A-1b)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from planova.layout import (
    DEFAULT_EXT_WALL_THICKNESS_M,
    DEFAULT_INT_WALL_THICKNESS_M,
    WallTopologyError,
    extract_atomic_walls,
    make_rect_polygon,
    normalize_segment,
)
from planova.layout.walls import _classify_segment
from planova.schema import (
    EPS,
    Building,
    Floor,
    Point2D,
    Rect,
    Room,
    RoomType,
    WallKind,
)
from planova.validation import IssueCode
from planova.validation.rules import check_walls_and_refs

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _make_room(
    room_id: str,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    room_type: RoomType = RoomType.LIVING,
) -> Room:
    return Room(
        id=room_id,
        type=room_type,
        name=room_id,
        polygon=make_rect_polygon(min_x, min_y, max_x, max_y),
    )


def _assemble_and_validate_walls(rooms: list[Room], walls: list[Any], mapping: dict[str, list[str]]) -> list[Any]:
    rebuilt_rooms = [r.model_copy(update={"wall_ids": mapping[r.id]}) for r in rooms]
    floor = Floor(id="floor_00", level=0, elevation_m=0.0, height_m=3.0, rooms=rebuilt_rooms, walls=walls)
    return check_walls_and_refs(floor)


def _assert_symmetry(walls: list[Any], mapping: dict[str, list[str]]) -> None:
    for wall in walls:
        assert wall.room_ids == sorted(set(wall.room_ids))
        assert wall.opening_ids == []
        for rid in wall.room_ids:
            assert wall.id in mapping[rid]
    for rid, wids in mapping.items():
        assert wids == sorted(set(wids))
        for wid in wids:
            match = next(w for w in walls if w.id == wid)
            assert rid in match.room_ids


def _load_fixture_rooms(name: str, floor_idx: int = 0) -> tuple[list[Room], Rect]:
    raw = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    bld = Building.model_validate(raw)
    rooms = [r.model_copy(update={"wall_ids": []}) for r in bld.floors[floor_idx].rooms]
    # Explicit footprint computed from the floor's actual occupied envelope.
    xs = [pt.x for r in rooms for pt in r.polygon]
    ys = [pt.y for r in rooms for pt in r.polygon]
    footprint = Rect(min_x=min(xs), min_y=min(ys), max_x=max(xs), max_y=max(ys))
    return rooms, footprint


# --- A. Normalization ---


def test_normalize_segment_orientations_and_errors() -> None:
    assert normalize_segment(Point2D(x=5, y=1), Point2D(x=1, y=1)) == (
        Point2D(x=1, y=1),
        Point2D(x=5, y=1),
    )
    assert normalize_segment(Point2D(x=2, y=8), Point2D(x=2, y=3)) == (
        Point2D(x=2, y=3),
        Point2D(x=2, y=8),
    )
    p1, p2 = Point2D(x=0, y=0), Point2D(x=4, y=0)
    assert normalize_segment(p1, p2) == (p1, p2)

    with pytest.raises(ValueError):
        normalize_segment(Point2D(x=1, y=1), Point2D(x=1, y=1))
    with pytest.raises(ValueError):
        normalize_segment(Point2D(x=1, y=1), Point2D(x=1, y=1 + EPS * 0.5))
    with pytest.raises(ValueError):
        normalize_segment(Point2D(x=0, y=0), Point2D(x=2, y=2))
    with pytest.raises(ValueError):
        normalize_segment(Point2D.model_construct(x=math.nan, y=0.0), Point2D(x=1, y=0))
    with pytest.raises(ValueError):
        normalize_segment(Point2D(x=0, y=0), Point2D(x=1, y=0), eps=0.0)


# --- B. Basic wall extraction ---


def test_empty_rooms_returns_empty() -> None:
    walls, mapping = extract_atomic_walls([], Rect(min_x=0, min_y=0, max_x=5, max_y=5))
    assert walls == []
    assert mapping == {}


def test_single_room_filling_rectangular_footprint() -> None:
    room = _make_room("room_001", 1, 1, 5, 4)
    walls, mapping = extract_atomic_walls([room], Rect(min_x=1, min_y=1, max_x=5, max_y=4))
    assert len(walls) == 4
    assert all(w.kind == WallKind.EXTERIOR for w in walls)
    assert all(w.thickness_m == DEFAULT_EXT_WALL_THICKNESS_M for w in walls)
    assert [w.id for w in walls] == ["wall_001", "wall_002", "wall_003", "wall_004"]
    assert mapping == {"room_001": ["wall_001", "wall_002", "wall_003", "wall_004"]}
    assert room.wall_ids == []  # input Room must not be mutated
    _assert_symmetry(walls, mapping)
    assert _assemble_and_validate_walls([room], walls, mapping) == []


def test_two_adjacent_rooms_share_single_interior_wall() -> None:
    r1 = _make_room("room_a", 0, 0, 4, 4, RoomType.LIVING)
    r2 = _make_room("room_b", 4, 0, 8, 4, RoomType.KITCHEN)
    walls, mapping = extract_atomic_walls([r1, r2], Rect(min_x=0, min_y=0, max_x=8, max_y=4))
    assert len(walls) == 7
    interior = [w for w in walls if w.kind == WallKind.INTERIOR]
    exterior = [w for w in walls if w.kind == WallKind.EXTERIOR]
    assert len(interior) == 1
    assert len(exterior) == 6
    assert interior[0].thickness_m == DEFAULT_INT_WALL_THICKNESS_M
    assert interior[0].room_ids == ["room_a", "room_b"]
    _assert_symmetry(walls, mapping)
    assert _assemble_and_validate_walls([r1, r2], walls, mapping) == []


# --- C. T-junction ---


def test_three_room_t_junction_splits_long_boundary() -> None:
    living = _make_room("living", 1, 1, 9, 5, RoomType.LIVING)
    bedroom = _make_room("bedroom", 1, 5, 5, 9, RoomType.BEDROOM)
    kitchen = _make_room("kitchen", 5, 5, 9, 9, RoomType.KITCHEN)
    rooms = [living, bedroom, kitchen]
    walls, mapping = extract_atomic_walls(rooms, Rect(min_x=1, min_y=1, max_x=9, max_y=9))

    assert all(len(w.room_ids) <= 2 for w in walls)
    # Long y=5 edge must be split into two atomic interior segments.
    mid_walls = [w for w in walls if w.start.y == 5.0 and w.end.y == 5.0]
    assert len(mid_walls) == 2
    assert [w.room_ids for w in mid_walls] == [
        ["bedroom", "living"],
        ["kitchen", "living"],
    ]
    assert all(w.kind == WallKind.INTERIOR for w in mid_walls)
    assert len(walls) == 10  # 3 interior + 7 exterior
    _assert_symmetry(walls, mapping)
    issues = _assemble_and_validate_walls(rooms, walls, mapping)
    assert issues == []


# --- D. Partial shared boundaries & staggered layouts ---


def test_staggered_layout_partial_horizontal_and_vertical_edges() -> None:
    r1 = _make_room("r1", 0, 0, 5, 4)
    r2 = _make_room("r2", 5, 0, 9, 4)
    r3 = _make_room("r3", 0, 4, 3, 8)
    r4 = _make_room("r4", 3, 4, 9, 8)
    rooms = [r1, r2, r3, r4]
    walls, mapping = extract_atomic_walls(rooms, Rect(min_x=0, min_y=0, max_x=9, max_y=8))

    mid_y4 = [w for w in walls if w.start.y == 4.0 and w.end.y == 4.0]
    assert [(w.start.x, w.end.x, w.room_ids) for w in mid_y4] == [
        (0.0, 3.0, ["r1", "r3"]),
        (3.0, 5.0, ["r1", "r4"]),
        (5.0, 9.0, ["r2", "r4"]),
    ]
    _assert_symmetry(walls, mapping)
    assert _assemble_and_validate_walls(rooms, walls, mapping) == []


# --- E. Existing fixtures integration ---


@pytest.mark.parametrize(
    ("fixture_name", "floor_idx", "expected_wall_count"),
    [
        ("1bhk_single_floor.json", 0, 13),
        ("3bhk_single_floor.json", 0, 24),
        ("two_storey_house.json", 0, 12),
        ("two_storey_house.json", 1, 12),
    ],
)
def test_existing_fixture_topologies_pass_validation(
    fixture_name: str,
    floor_idx: int,
    expected_wall_count: int,
) -> None:
    rooms, footprint = _load_fixture_rooms(fixture_name, floor_idx)
    walls, mapping = extract_atomic_walls(rooms, footprint, start_index=1 + floor_idx * 100)
    assert len(walls) == expected_wall_count
    _assert_symmetry(walls, mapping)
    issues = _assemble_and_validate_walls(rooms, walls, mapping)
    assert issues == []
    assert not any(i.code == IssueCode.WALL_KIND_MISMATCH for i in issues)


# --- F. Complex footprints ---


def test_l_shaped_footprint() -> None:
    footprint = Polygon([(0, 0), (8, 0), (8, 4), (4, 4), (4, 8), (0, 8)])
    r1 = _make_room("r1", 0, 0, 4, 4)
    r2 = _make_room("r2", 4, 0, 8, 4)
    r3 = _make_room("r3", 0, 4, 4, 8)
    rooms = [r1, r2, r3]
    walls, mapping = extract_atomic_walls(rooms, footprint)
    assert len(walls) == 10  # 2 interior + 8 exterior
    assert _assemble_and_validate_walls(rooms, walls, mapping) == []


def test_u_shaped_footprint() -> None:
    footprint = Polygon(
        [(0, 0), (9, 0), (9, 6), (6, 6), (6, 3), (3, 3), (3, 6), (0, 6)]
    )
    r1 = _make_room("r1", 0, 0, 3, 6)
    r2 = _make_room("r2", 3, 0, 6, 3)
    r3 = _make_room("r3", 6, 0, 9, 6)
    rooms = [r1, r2, r3]
    walls, mapping = extract_atomic_walls(rooms, footprint)
    assert _assemble_and_validate_walls(rooms, walls, mapping) == []
    interior = [w for w in walls if w.kind == WallKind.INTERIOR]
    assert len(interior) == 2


def test_stepped_footprint() -> None:
    footprint = Polygon([(0, 0), (6, 0), (6, 3), (4, 3), (4, 6), (2, 6), (2, 9), (0, 9)])
    rooms = [
        _make_room("r1", 0, 0, 6, 3),
        _make_room("r2", 0, 3, 4, 6),
        _make_room("r3", 0, 6, 2, 9),
    ]
    walls, mapping = extract_atomic_walls(rooms, footprint)
    assert _assemble_and_validate_walls(rooms, walls, mapping) == []


def test_courtyard_footprint_with_interior_ring() -> None:
    outer = [(0, 0), (9, 0), (9, 9), (0, 9)]
    hole = [(3, 3), (6, 3), (6, 6), (3, 6)]
    footprint = Polygon(outer, holes=[hole])
    rooms = [
        _make_room("south", 0, 0, 9, 3),
        _make_room("north", 0, 6, 9, 9),
        _make_room("west", 0, 3, 3, 6),
        _make_room("east", 6, 3, 9, 6),
    ]
    walls, mapping = extract_atomic_walls(rooms, footprint)
    assert _assemble_and_validate_walls(rooms, walls, mapping) == []
    # Courtyard edges at y=3, y=6, x=3, x=6 must all be exterior.
    courtyard_walls = [
        w
        for w in walls
        if (w.start.y == w.end.y == 3.0 and w.start.x == 3.0 and w.end.x == 6.0)
        or (w.start.y == w.end.y == 6.0 and w.start.x == 3.0 and w.end.x == 6.0)
        or (w.start.x == w.end.x == 3.0 and w.start.y == 3.0 and w.end.y == 6.0)
        or (w.start.x == w.end.x == 6.0 and w.start.y == 3.0 and w.end.y == 6.0)
    ]
    assert len(courtyard_walls) == 4
    assert all(w.kind == WallKind.EXTERIOR for w in courtyard_walls)


def test_partial_footprint_edge_splits_and_flags_ambiguous_interior_half() -> None:
    # Room top edge runs x=0..6 along y=4; L-footprint boundary only covers x=0..3 along y=4.
    footprint = Polygon([(0, 0), (6, 0), (6, 8), (3, 8), (3, 4), (0, 4)])
    r1 = _make_room("r1", 0, 0, 6, 4)
    with pytest.raises(WallTopologyError) as exc_info:
        extract_atomic_walls([r1], footprint)
    assert exc_info.value.code == "ambiguous_single_room_segment"
    assert exc_info.value.room_ids == ("r1",)
    assert exc_info.value.segment == (Point2D(x=3.0, y=4.0), Point2D(x=6.0, y=4.0))


# --- G. Determinism ---


def test_room_order_independence_and_repeatability() -> None:
    rooms, footprint = _load_fixture_rooms("3bhk_single_floor.json")
    baseline = extract_atomic_walls(rooms, footprint)
    assert baseline == extract_atomic_walls(rooms, footprint)

    rng = random.Random(42)
    shuffled = list(rooms)
    rng.shuffle(shuffled)
    assert extract_atomic_walls(shuffled, footprint) == baseline


# --- H. Multi-floor IDs & reserved_ids ---


def test_multi_floor_ids_and_reserved_id_collision() -> None:
    rooms_0, fp_0 = _load_fixture_rooms("two_storey_house.json", 0)
    rooms_1, fp_1 = _load_fixture_rooms("two_storey_house.json", 1)
    walls_0, _ = extract_atomic_walls(rooms_0, fp_0, start_index=1)
    ids_0 = {w.id for w in walls_0}
    walls_1, _ = extract_atomic_walls(rooms_1, fp_1, start_index=101, reserved_ids=ids_0)
    ids_1 = {w.id for w in walls_1}
    assert ids_0.isdisjoint(ids_1)

    with pytest.raises(WallTopologyError) as exc_info:
        extract_atomic_walls(rooms_1, fp_1, start_index=1, reserved_ids=ids_0)
    assert exc_info.value.code == "wall_id_collision"


# --- I. EPS tolerance ---


def test_eps_tolerance_merges_near_collinear_and_rejects_chaining() -> None:
    r1 = _make_room("r1", 0.0, 0.0, 4.0, 4.0)
    r2 = _make_room("r2", 4.0 + 1e-9, 0.0, 8.0, 4.0)
    fp = Rect(min_x=0.0, min_y=0.0, max_x=8.0, max_y=4.0)
    walls, _ = extract_atomic_walls([r1, r2], fp)
    assert len(walls) == 7
    assert all(math.hypot(w.end.x - w.start.x, w.end.y - w.start.y) > EPS for w in walls)

    # Three rooms creating a chained x-offset span > EPS (0.0 -> +0.6e-6 -> +1.2e-6).
    c1 = _make_room("c1", 0.0, 0.0, 4.0, 2.0)
    c2 = _make_room("c2", 0.0, 2.0, 4.0 + 0.6e-6, 4.0)
    c3 = _make_room("c3", 0.0, 4.0, 4.0 + 1.2e-6, 6.0)
    fp_chain = Rect(min_x=0.0, min_y=0.0, max_x=4.0 + 1.2e-6, max_y=6.0)
    with pytest.raises(WallTopologyError) as exc_info:
        extract_atomic_walls([c1, c2, c3], fp_chain)
    assert exc_info.value.code == "tolerance_ambiguity"


# --- J. Error handling ---


def test_error_handling_cases() -> None:
    fp = Rect(min_x=0, min_y=0, max_x=8, max_y=4)

    # Duplicate room IDs
    with pytest.raises(WallTopologyError) as exc_dup:
        extract_atomic_walls([_make_room("r1", 0, 0, 4, 4), _make_room("r1", 4, 0, 8, 4)], fp)
    assert exc_dup.value.code == "duplicate_room_id"

    # Invalid / CW / non-rectangular room polygon
    cw_room = Room.model_construct(
        id="cw",
        type=RoomType.LIVING,
        name="CW",
        polygon=list(reversed(make_rect_polygon(0, 0, 4, 4))),
        wall_ids=[],
        floor_material_id=None,
        wall_material_id=None,
        ceiling_material_id=None,
        furniture=[],
        lights=[],
    )
    with pytest.raises(WallTopologyError) as exc_poly:
        extract_atomic_walls([cw_room], fp)
    assert exc_poly.value.code == "invalid_room_polygon"

    # Invalid footprints (diagonal edge, empty, MultiPolygon, non-finite)
    with pytest.raises(WallTopologyError) as exc_diag:
        extract_atomic_walls([], Polygon([(0, 0), (4, 0), (3, 4)]))
    assert exc_diag.value.code == "invalid_footprint"

    with pytest.raises(WallTopologyError) as exc_empty:
        extract_atomic_walls([], Polygon())
    assert exc_empty.value.code == "invalid_footprint"

    with pytest.raises(WallTopologyError) as exc_multi:
        extract_atomic_walls([], MultiPolygon([box(0, 0, 2, 2), box(4, 0, 6, 2)]))  # type: ignore[arg-type]
    assert exc_multi.value.code == "invalid_footprint"

    # Room outside footprint
    with pytest.raises(WallTopologyError) as exc_out:
        extract_atomic_walls([_make_room("r1", 0, 0, 9, 4)], fp)
    assert exc_out.value.code == "room_outside_footprint"

    # Overlapping rooms
    with pytest.raises(WallTopologyError) as exc_ov:
        extract_atomic_walls([_make_room("r1", 0, 0, 5, 4), _make_room("r2", 3, 0, 8, 4)], fp)
    assert exc_ov.value.code == "overlapping_rooms"

    # Ambiguous single-room interior edge (footprint wider than single room)
    with pytest.raises(WallTopologyError) as exc_amb:
        extract_atomic_walls([_make_room("r1", 0, 0, 4, 4)], fp)
    assert exc_amb.value.code == "ambiguous_single_room_segment"

    # Direct classification guards: 2 rooms on footprint, 3 rooms on segment
    with pytest.raises(WallTopologyError) as exc_inv:
        _classify_segment(
            "h",
            Point2D(x=0, y=0),
            Point2D(x=4, y=0),
            ("r1", "r2"),
            True,
            DEFAULT_EXT_WALL_THICKNESS_M,
            DEFAULT_INT_WALL_THICKNESS_M,
        )
    assert exc_inv.value.code == "invalid_topology"

    with pytest.raises(WallTopologyError) as exc_three:
        _classify_segment(
            "h",
            Point2D(x=0, y=0),
            Point2D(x=4, y=0),
            ("r1", "r2", "r3"),
            False,
            DEFAULT_EXT_WALL_THICKNESS_M,
            DEFAULT_INT_WALL_THICKNESS_M,
        )
    assert exc_three.value.code == "too_many_rooms_on_segment"

    # Invalid arguments
    for kwargs in (
        {"ext_thickness_m": 0.0},
        {"int_thickness_m": -0.1},
        {"eps": 0.0},
        {"id_prefix": ""},
        {"start_index": -1},
        {"start_index": True},
    ):
        with pytest.raises(ValueError):
            extract_atomic_walls([], fp, **kwargs)  # type: ignore[arg-type]
