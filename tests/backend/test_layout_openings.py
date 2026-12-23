"""Tests for Planova door and window placement (Step 3A-1c)."""

from __future__ import annotations

import math
import random

import pytest

from planova.layout import (
    DEFAULT_EDGE_MARGIN_M,
    DEFAULT_OPENING_GAP_M,
    attach_opening_to_wall,
    available_wall_intervals,
    extract_atomic_walls,
    make_rect_polygon,
    place_door_on_wall,
    place_window_on_wall,
)
from planova.schema import (
    EPS,
    Building,
    Door,
    DoorSwing,
    Floor,
    Plot,
    Point2D,
    Rect,
    Room,
    RoomType,
    Wall,
    WallKind,
    Window,
)
from planova.validation import validate_building
from planova.validation.geometry import opening_segment_endpoints


def _wall(
    wall_id: str = "wall_001",
    start: tuple[float, float] = (0.0, 0.0),
    end: tuple[float, float] = (5.0, 0.0),
    kind: WallKind = WallKind.EXTERIOR,
    room_ids: list[str] | None = None,
) -> Wall:
    return Wall(
        id=wall_id,
        start=Point2D(x=start[0], y=start[1]),
        end=Point2D(x=end[0], y=end[1]),
        thickness_m=0.23 if kind == WallKind.EXTERIOR else 0.115,
        kind=kind,
        room_ids=["room_001"] if room_ids is None else room_ids,
        opening_ids=[],
    )


def _door(door_id: str, wall_id: str, offset_m: float, width_m: float = 1.0) -> Door:
    return Door(
        id=door_id,
        wall_id=wall_id,
        offset_m=offset_m,
        width_m=width_m,
        height_m=2.1,
        swing=DoorSwing.LEFT,
        opens_into_room_id=None,
    )


def _window(
    window_id: str,
    wall_id: str,
    offset_m: float,
    width_m: float = 1.0,
    sill_height_m: float = 0.9,
) -> Window:
    return Window(
        id=window_id,
        wall_id=wall_id,
        offset_m=offset_m,
        width_m=width_m,
        height_m=1.2,
        sill_height_m=sill_height_m,
    )


# --- A. Available intervals ---


def test_available_wall_intervals_empty_and_margins() -> None:
    w = _wall(end=(5.0, 0.0))
    assert DEFAULT_EDGE_MARGIN_M == 0.1
    assert DEFAULT_OPENING_GAP_M == 0.0
    assert available_wall_intervals(w) == [pytest.approx((0.1, 4.9))]
    assert available_wall_intervals(w, edge_margin_m=0.0) == [pytest.approx((0.0, 5.0))]
    assert available_wall_intervals(_wall(end=(0.2, 0.0)), edge_margin_m=0.1) == []
    assert available_wall_intervals(_wall(end=(0.15, 0.0)), edge_margin_m=0.1) == []


def _assert_intervals_approx(
    actual: list[tuple[float, float]],
    expected: list[tuple[float, float]],
) -> None:
    assert len(actual) == len(expected)
    for (a0, a1), (e0, e1) in zip(actual, expected):
        assert a0 == pytest.approx(e0)
        assert a1 == pytest.approx(e1)


def test_available_wall_intervals_openings_touching_and_gap() -> None:
    w = _wall(end=(6.0, 0.0))
    d1 = _door("d1", w.id, offset_m=1.5, width_m=1.0)  # [1.0, 2.0]
    w1 = _window("w1", w.id, offset_m=4.5, width_m=1.0)  # [4.0, 5.0]

    # Unsorted input produces identical sorted intervals
    free_a = available_wall_intervals(w, [d1, w1])
    free_b = available_wall_intervals(w, [w1, d1])
    assert free_a == free_b
    _assert_intervals_approx(free_a, [(0.1, 1.0), (2.0, 4.0), (5.0, 5.9)])

    # Touching existing openings allowed when gap_m=0.0
    d2 = _door("d2", w.id, offset_m=2.5, width_m=1.0)  # [2.0, 3.0], touches d1
    _assert_intervals_approx(available_wall_intervals(w, [d1, d2]), [(0.1, 1.0), (3.0, 5.9)])

    # Positive gap expands occupied intervals on both sides
    _assert_intervals_approx(
        available_wall_intervals(w, [d1, w1], gap_m=0.2),
        [(0.1, 0.8), (2.2, 3.8), (5.2, 5.9)],
    )


def test_available_wall_intervals_rejects_invalid_inputs() -> None:
    w = _wall(end=(4.0, 0.0))
    with pytest.raises(ValueError, match="wall_other"):
        available_wall_intervals(w, [_door("d1", "wall_other", 2.0)])
    with pytest.raises(ValueError, match="Duplicate"):
        available_wall_intervals(w, [_door("d1", w.id, 1.0, 0.8), _window("d1", w.id, 3.0, 0.8)])
    with pytest.raises(ValueError, match="does not fit"):
        available_wall_intervals(w, [_door("d1", w.id, 3.8, 1.0)])
    with pytest.raises(ValueError, match="overlap"):
        available_wall_intervals(w, [_door("d1", w.id, 1.5, 1.0), _window("w1", w.id, 2.2, 1.0)])
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            available_wall_intervals(w, gap_m=bad)
        with pytest.raises(ValueError):
            available_wall_intervals(w, edge_margin_m=bad)
    for bad_eps in (0.0, -1e-6, math.nan, math.inf):
        with pytest.raises(ValueError):
            available_wall_intervals(w, eps=bad_eps)


# --- B. Door placement ---


@pytest.mark.parametrize("swing", list(DoorSwing))
def test_place_door_centered_and_all_swings(swing: DoorSwing) -> None:
    w = _wall(end=(4.5, 0.0), room_ids=["room_001", "room_002"])
    door = place_door_on_wall(
        w,
        door_id="door_001",
        width_m=0.9,
        height_m=2.1,
        swing=swing,
        opens_into_room_id="room_002",
        floor_height_m=3.0,
    )
    assert door is not None
    assert door.offset_m == pytest.approx(2.25)  # exact midpoint, not grid-snapped
    assert door.swing == swing
    assert door.opens_into_room_id == "room_002"


def test_place_door_explicit_collision_and_validation_errors() -> None:
    w = _wall(end=(5.0, 0.0), room_ids=["room_001"])
    existing = [_window("win_001", w.id, offset_m=2.5, width_m=1.2)]  # [1.9, 3.1]

    d_ok = place_door_on_wall(
        w, door_id="d1", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT,
        existing_openings=existing, offset_m=1.0,
    )
    assert d_ok is not None and d_ok.offset_m == pytest.approx(1.0)

    # Colliding explicit offset returns None
    assert place_door_on_wall(
        w, door_id="d_hit", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT,
        existing_openings=existing, offset_m=2.0,
    ) is None
    # Outside wall / violates margin returns None
    assert place_door_on_wall(
        w, door_id="d_out", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT, offset_m=4.9,
    ) is None
    # Wider than wall returns None
    assert place_door_on_wall(
        w, door_id="d_wide", width_m=5.0, height_m=2.1, swing=DoorSwing.LEFT,
    ) is None

    # Invalid opens_into_room_id, height > floor_height, reserved_ids collision -> ValueError
    with pytest.raises(ValueError, match="opens_into_room_id"):
        place_door_on_wall(
            w, door_id="d_bad", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT,
            opens_into_room_id="room_999",
        )
    with pytest.raises(ValueError, match="exceeds floor height"):
        place_door_on_wall(
            w, door_id="d_tall", width_m=0.9, height_m=3.2, swing=DoorSwing.LEFT,
            floor_height_m=3.0,
        )
    with pytest.raises(ValueError, match="reserved_ids"):
        place_door_on_wall(
            w, door_id="d_res", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT,
            reserved_ids={"d_res"},
        )
    with pytest.raises(ValueError):
        place_door_on_wall(
            w, door_id="", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT,
        )


# --- C. Window placement ---


def test_place_window_sill_and_height_rules() -> None:
    w = _wall(end=(4.0, 0.0))
    win = place_window_on_wall(
        w, window_id="win_001", width_m=1.5, height_m=1.2, sill_height_m=0.9, floor_height_m=3.0
    )
    assert win is not None and win.offset_m == pytest.approx(2.0)

    # Zero sill & exact floor height match allowed
    full_win = place_window_on_wall(
        w, window_id="win_full", width_m=1.2, height_m=3.0, sill_height_m=0.0,
        floor_height_m=3.0, offset_m=1.5,
    )
    assert full_win is not None

    # Exceeds floor height -> ValueError
    with pytest.raises(ValueError, match="exceeds floor height"):
        place_window_on_wall(
            w, window_id="win_tall", width_m=1.0, height_m=1.5, sill_height_m=1.6, floor_height_m=3.0
        )
    # Negative sill -> ValueError
    with pytest.raises(ValueError, match="non-negative"):
        place_window_on_wall(
            w, window_id="win_neg", width_m=1.0, height_m=1.2, sill_height_m=-0.1
        )
    # Reserved ID collision -> ValueError
    with pytest.raises(ValueError, match="reserved_ids"):
        place_window_on_wall(
            w, window_id="win_res", width_m=1.0, height_m=1.2, sill_height_m=0.9,
            reserved_ids={"win_res"},
        )
    # Insufficient space -> None
    assert place_window_on_wall(
        _wall(end=(1.0, 0.0)), window_id="win_big", width_m=1.2, height_m=1.2, sill_height_m=0.9
    ) is None


# --- D. Mixed openings, widest interval & tie-breaking ---


def test_mixed_openings_widest_and_tie_break_lowest_midpoint() -> None:
    w = _wall(end=(6.0, 0.0))
    # Centered door occupies [2.5, 3.5]; remaining free intervals are symmetric: [0.1, 2.5] and [3.5, 5.9]
    d1 = place_door_on_wall(w, door_id="d1", width_m=1.0, height_m=2.1, swing=DoorSwing.LEFT)
    assert d1 is not None and d1.offset_m == pytest.approx(3.0)

    # Tie-break picks lowest midpoint interval [0.1, 2.5] -> offset 1.3
    w1 = place_window_on_wall(
        w, window_id="w1", width_m=1.0, height_m=1.2, sill_height_m=0.9, existing_openings=[d1]
    )
    assert w1 is not None and w1.offset_m == pytest.approx(1.3)

    # Next widest interval is [3.5, 5.9] -> offset 4.7
    w2 = place_window_on_wall(
        w, window_id="w2", width_m=1.0, height_m=1.2, sill_height_m=0.9, existing_openings=[d1, w1]
    )
    assert w2 is not None and w2.offset_m == pytest.approx(4.7)

    # Touching vs positive gap
    w_touch = _wall(end=(2.0, 0.0))
    base = place_door_on_wall(
        w_touch, door_id="base", width_m=1.0, height_m=2.1, swing=DoorSwing.LEFT,
        offset_m=0.5, edge_margin_m=0.0,
    )
    assert base is not None
    touching = place_window_on_wall(
        w_touch, window_id="wt", width_m=1.0, height_m=1.2, sill_height_m=0.9,
        existing_openings=[base], edge_margin_m=0.0, gap_m=0.0,
    )
    assert touching is not None and touching.offset_m == pytest.approx(1.5)
    assert place_window_on_wall(
        w_touch, window_id="wg", width_m=1.0, height_m=1.2, sill_height_m=0.9,
        existing_openings=[base], edge_margin_m=0.0, gap_m=0.1,
    ) is None


# --- E. Orientations including reversed walls ---


@pytest.mark.parametrize(
    ("start", "end", "expected_seg"),
    [
        ((0.0, 0.0), (4.0, 0.0), ((1.5, 0.0), (2.5, 0.0))),
        ((4.0, 0.0), (0.0, 0.0), ((2.5, 0.0), (1.5, 0.0))),
        ((2.0, 1.0), (2.0, 5.0), ((2.0, 2.5), (2.0, 3.5))),
        ((2.0, 5.0), (2.0, 1.0), ((2.0, 3.5), (2.0, 2.5))),
    ],
)
def test_orientation_and_reversed_wall_endpoints(
    start: tuple[float, float],
    end: tuple[float, float],
    expected_seg: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    w = _wall(start=start, end=end)
    d = place_door_on_wall(w, door_id="d1", width_m=1.0, height_m=2.1, swing=DoorSwing.LEFT)
    assert d is not None and d.offset_m == pytest.approx(2.0)
    seg = opening_segment_endpoints(w.start, w.end, d.offset_m, d.width_m)
    assert seg is not None
    assert seg[0] == pytest.approx(expected_seg[0])
    assert seg[1] == pytest.approx(expected_seg[1])


# --- F. EPS tolerance ---


def test_eps_boundary_fit_and_rejection() -> None:
    w = _wall(end=(2.0, 0.0))
    # Exact fit at zero margin
    assert place_door_on_wall(
        w, door_id="d_exact", width_m=2.0, height_m=2.1, swing=DoorSwing.LEFT, edge_margin_m=0.0
    ) is not None
    # Slightly wider within EPS allowed
    assert place_door_on_wall(
        w, door_id="d_eps_ok", width_m=2.0 + 0.5 * EPS, height_m=2.1,
        swing=DoorSwing.LEFT, edge_margin_m=0.0,
    ) is not None
    # Wider beyond EPS rejected
    assert place_door_on_wall(
        w, door_id="d_eps_bad", width_m=2.0 + 2.0 * EPS, height_m=2.1,
        swing=DoorSwing.LEFT, edge_margin_m=0.0,
    ) is None


# --- G. Reference synchronization ---


def test_attach_opening_to_wall_immutable_and_strict() -> None:
    w0 = _wall(end=(5.0, 0.0))
    win = place_window_on_wall(w0, window_id="win_002", width_m=1.0, height_m=1.2, sill_height_m=0.9, offset_m=3.5)
    door = place_door_on_wall(w0, door_id="door_001", width_m=1.0, height_m=2.1, swing=DoorSwing.LEFT, offset_m=1.2)
    assert win is not None and door is not None

    w1 = attach_opening_to_wall(w0, win)
    w2 = attach_opening_to_wall(w1, door)
    assert w0.opening_ids == []  # original not mutated
    assert w1.opening_ids == ["win_002"]
    assert w2.opening_ids == ["door_001", "win_002"]

    with pytest.raises(ValueError, match="already attached"):
        attach_opening_to_wall(w2, door)
    with pytest.raises(ValueError, match="expected"):
        attach_opening_to_wall(w0, _door("d_other", "wall_999", 1.0))


# --- H. Full Pydantic & validation integration ---


def test_full_building_integration_zero_errors_zero_warnings() -> None:
    r1 = Room(id="room_001", type=RoomType.LIVING, name="Living", polygon=make_rect_polygon(1, 1, 5, 5))
    r2 = Room(id="room_002", type=RoomType.KITCHEN, name="Kitchen", polygon=make_rect_polygon(5, 1, 9, 5))
    footprint = Rect(min_x=1, min_y=1, max_x=9, max_y=5)
    walls, room_wall_ids = extract_atomic_walls([r1, r2], footprint)

    # Identify entrance (south wall of room_001), shared wall, and east exterior wall of room_002.
    south_r1 = next(w for w in walls if w.room_ids == ["room_001"] and w.start.y == w.end.y == 1.0)
    shared = next(w for w in walls if w.kind == WallKind.INTERIOR)
    east_r2 = next(w for w in walls if w.room_ids == ["room_002"] and w.start.x == w.end.x == 9.0)

    d_ent = place_door_on_wall(
        south_r1, door_id="door_001", width_m=1.0, height_m=2.1, swing=DoorSwing.LEFT,
        opens_into_room_id="room_001", floor_height_m=3.0,
    )
    d_int = place_door_on_wall(
        shared, door_id="door_002", width_m=0.9, height_m=2.1, swing=DoorSwing.RIGHT,
        opens_into_room_id="room_002", floor_height_m=3.0,
    )
    win = place_window_on_wall(
        east_r2, window_id="win_001", width_m=1.2, height_m=1.2, sill_height_m=0.9,
        floor_height_m=3.0,
    )
    assert d_ent is not None and d_int is not None and win is not None

    wall_updates = {
        south_r1.id: attach_opening_to_wall(south_r1, d_ent),
        shared.id: attach_opening_to_wall(shared, d_int),
        east_r2.id: attach_opening_to_wall(east_r2, win),
    }
    final_walls = [wall_updates.get(w.id, w) for w in walls]
    final_rooms = [r.model_copy(update={"wall_ids": room_wall_ids[r.id]}) for r in (r1, r2)]
    floor = Floor(
        id="floor_00", level=0, elevation_m=0.0, height_m=3.0,
        rooms=final_rooms, walls=final_walls, doors=[d_ent, d_int], windows=[win], stairs=[],
    )
    bld = Building(
        id="bld_test",
        name="Generated Test",
        plot=Plot(width_m=10.0, length_m=6.0, setbacks_m={"front": 1.0, "back": 1.0, "left": 1.0, "right": 1.0}),
        floors=[floor],
    )
    report = validate_building(bld)
    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []


# --- I. Determinism ---


def test_determinism_with_shuffled_existing_openings() -> None:
    w = _wall(end=(8.0, 0.0))
    openings = [
        _door("d1", w.id, offset_m=1.2, width_m=0.9),
        _window("w1", w.id, offset_m=3.0, width_m=1.0),
        _window("w2", w.id, offset_m=6.5, width_m=1.2),
    ]
    base_intervals = available_wall_intervals(w, openings)
    base_door = place_door_on_wall(w, door_id="d_new", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT, existing_openings=openings)

    rng = random.Random(7)
    shuffled = list(openings)
    rng.shuffle(shuffled)
    assert available_wall_intervals(w, shuffled) == base_intervals
    assert place_door_on_wall(w, door_id="d_new", width_m=0.9, height_m=2.1, swing=DoorSwing.LEFT, existing_openings=shuffled) == base_door
