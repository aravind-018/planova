"""Unit tests for Planova layout geometry primitives (Step 3A-1a)."""

from __future__ import annotations

import math

import pytest

from planova.layout import (
    DEFAULT_GRID_M,
    METRES_PER_FOOT,
    ft_to_m,
    grid_to_world,
    inset_rect,
    m_to_ft,
    make_rect_polygon,
    polygon_to_rect,
    rect_area_m2,
    rect_dimensions,
    rect_to_polygon,
    shared_edge_segment,
    snap_point,
    split_rect_horizontal,
    split_rect_vertical,
    world_to_grid,
)
from planova.schema import EPS, Point2D, Rect, Room, RoomType
from planova.validation.geometry import signed_area


# --- A. Unit conversions ---


def test_unit_conversion_round_trips_and_signed_values() -> None:
    assert METRES_PER_FOOT == 0.3048
    assert ft_to_m(1.0) == pytest.approx(0.3048)
    assert ft_to_m(30.0) == pytest.approx(9.144)
    assert m_to_ft(ft_to_m(40.0)) == pytest.approx(40.0)
    assert ft_to_m(m_to_ft(12.5)) == pytest.approx(12.5)
    assert ft_to_m(0.0) == 0.0
    assert ft_to_m(-10.0) == pytest.approx(-3.048)
    assert m_to_ft(-3.048) == pytest.approx(-10.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, False])
def test_unit_conversion_rejects_non_finite_and_bool(bad: float) -> None:
    with pytest.raises(ValueError):
        ft_to_m(bad)
    with pytest.raises(ValueError):
        m_to_ft(bad)


# --- B. Grid operations ---


def test_snap_point_and_invalid_inputs() -> None:
    p = snap_point(Point2D(x=1.23, y=-2.78))
    assert p == Point2D(x=1.25, y=-2.8)
    assert snap_point(Point2D(x=0.14, y=0.36), grid_m=0.25) == Point2D(x=0.25, y=0.25)
    assert DEFAULT_GRID_M == 0.05

    for bad_grid in (0.0, -0.05, math.nan, math.inf):
        with pytest.raises(ValueError):
            snap_point(Point2D(x=1.0, y=1.0), grid_m=bad_grid)

    with pytest.raises(ValueError):
        snap_point(Point2D.model_construct(x=math.nan, y=1.0))


def test_grid_to_world_and_world_to_grid_with_origin_and_negatives() -> None:
    origin = Point2D(x=1.5, y=-0.5)
    cell_m = 0.5

    w_pos = grid_to_world(4, 3, origin, cell_m)
    assert w_pos == Point2D(x=3.5, y=1.0)
    assert world_to_grid(w_pos, origin, cell_m) == (4, 3)

    w_neg = grid_to_world(-3, -2, origin, cell_m)
    assert w_neg == Point2D(x=0.0, y=-1.5)
    assert world_to_grid(w_neg, origin, cell_m) == (-3, -2)

    # Round-trip within half-cell snapping tolerance
    pt = Point2D(x=2.62, y=-1.18)
    gx, gy = world_to_grid(pt, origin, cell_m)
    snapped = grid_to_world(gx, gy, origin, cell_m)
    assert abs(snapped.x - pt.x) <= cell_m * 0.5 + EPS
    assert abs(snapped.y - pt.y) <= cell_m * 0.5 + EPS


def test_grid_rounding_half_to_even_and_snap_consistency() -> None:
    origin = Point2D(x=0.0, y=0.0)
    cell = 0.5

    # Exact positive and negative half-grid values round to nearest even index
    assert world_to_grid(Point2D(x=0.25, y=-0.25), origin, cell) == (0, 0)
    assert world_to_grid(Point2D(x=0.75, y=-0.75), origin, cell) == (2, -2)
    assert world_to_grid(Point2D(x=1.25, y=-1.25), origin, cell) == (2, -2)
    assert world_to_grid(Point2D(x=1.75, y=-1.75), origin, cell) == (4, -4)

    # snap_point() agrees exactly with grid_to_world(*world_to_grid(...))
    for pt in (
        Point2D(x=0.25, y=-0.25),
        Point2D(x=0.75, y=-0.75),
        Point2D(x=1.25, y=-1.25),
        Point2D(x=1.75, y=-1.75),
        Point2D(x=0.15, y=-0.15),
    ):
        step = 0.05 if abs(pt.x) == 0.15 else cell
        gx, gy = world_to_grid(pt, origin, step)
        assert snap_point(pt, grid_m=step) == grid_to_world(gx, gy, origin, step)

    # Values immediately below and above half-grid boundaries (positive and negative)
    delta = 1e-9
    assert world_to_grid(Point2D(x=0.25 - delta, y=0.25 + delta), origin, cell) == (0, 1)
    assert world_to_grid(Point2D(x=0.75 - delta, y=0.75 + delta), origin, cell) == (1, 2)
    assert world_to_grid(Point2D(x=-0.25 + delta, y=-0.25 - delta), origin, cell) == (0, -1)
    assert world_to_grid(Point2D(x=-0.75 + delta, y=-0.75 - delta), origin, cell) == (-1, -2)

    # Exact decimal case avoiding binary float drift (0.15 / 0.05 == 3)
    assert world_to_grid(Point2D(x=0.15, y=-0.15), origin, 0.05) == (3, -3)
    assert snap_point(Point2D(x=0.15, y=-0.15), grid_m=0.05) == Point2D(x=0.15, y=-0.15)
    assert grid_to_world(3, -3, origin, 0.05) == Point2D(x=0.15, y=-0.15)

    # Non-zero origin with exact half-grid offset
    shifted_origin = Point2D(x=1.0, y=-2.0)
    assert world_to_grid(Point2D(x=1.25, y=-1.75), shifted_origin, cell) == (0, 0)
    assert world_to_grid(Point2D(x=1.75, y=-2.75), shifted_origin, cell) == (2, -2)
    assert grid_to_world(2, -2, shifted_origin, cell) == Point2D(x=2.0, y=-3.0)

    # Deterministic repeated calls
    assert world_to_grid(Point2D(x=0.75, y=-0.75), origin, cell) == world_to_grid(
        Point2D(x=0.75, y=-0.75), origin, cell
    )
    assert snap_point(Point2D(x=0.75, y=-0.75), grid_m=cell) == snap_point(
        Point2D(x=0.75, y=-0.75), grid_m=cell
    )


def test_split_rect_half_grid_uses_round_half_to_even() -> None:
    rect = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0)
    # 0.75 / 0.5 == 1.5 -> 2 -> 1.0 (even grid index)
    left, right = split_rect_vertical(rect, 0.75, grid_m=0.5)
    assert left.max_x == 1.0
    assert right.min_x == 1.0
    # 1.25 / 0.5 == 2.5 -> 2 -> 1.0 (even grid index)
    bottom, top = split_rect_horizontal(rect, 1.25, grid_m=0.5)
    assert bottom.max_y == 1.0
    assert top.min_y == 1.0


def test_grid_operations_reject_invalid_args() -> None:
    origin = Point2D(x=0.0, y=0.0)
    with pytest.raises(ValueError):
        grid_to_world(True, 0, origin, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        grid_to_world(0, 1.5, origin, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        grid_to_world(0, 0, origin, 0.0)
    with pytest.raises(ValueError):
        grid_to_world(0, 0, Point2D.model_construct(x=math.inf, y=0.0), 0.5)
    with pytest.raises(ValueError):
        world_to_grid(Point2D(x=1.0, y=1.0), origin, -0.5)
    with pytest.raises(ValueError):
        world_to_grid(Point2D.model_construct(x=1.0, y=math.nan), origin, 0.5)


# --- C. Rectangle construction ---


def test_make_rect_polygon_ccw_and_accepted_by_room_schema() -> None:
    poly = make_rect_polygon(1.0, 2.0, 5.0, 6.0)
    assert len(poly) == 4
    assert poly == [
        Point2D(x=1.0, y=2.0),
        Point2D(x=5.0, y=2.0),
        Point2D(x=5.0, y=6.0),
        Point2D(x=1.0, y=6.0),
    ]
    assert signed_area(poly) == pytest.approx(16.0)

    room = Room(id="room_001", type=RoomType.LIVING, name="Living", polygon=poly)
    assert room.area_m2 == pytest.approx(16.0)


def test_rect_round_trip_dimensions_area_and_insetting() -> None:
    rect = Rect(min_x=1.0, min_y=2.0, max_x=5.5, max_y=6.0)
    poly = rect_to_polygon(rect)
    assert polygon_to_rect(poly) == rect
    # Rotated starting corner still represents the same valid CCW rectangle
    rotated = poly[2:] + poly[:2]
    assert polygon_to_rect(rotated) == rect
    assert rect_dimensions(rect) == pytest.approx((4.5, 4.0))
    assert rect_area_m2(rect) == pytest.approx(18.0)

    inset = inset_rect(rect, 0.5)
    assert inset == Rect(min_x=1.5, min_y=2.5, max_x=5.0, max_y=5.5)
    assert inset_rect(rect, 0.0) == rect

    with pytest.raises(ValueError):
        inset_rect(rect, -0.1)
    with pytest.raises(ValueError):
        inset_rect(rect, 2.0)  # collapses y-extent (4.0 - 4.0 == 0)
    with pytest.raises(ValueError):
        inset_rect(rect, 3.0)


def test_invalid_rectangle_and_non_rectangular_polygon_rejected() -> None:
    with pytest.raises(ValueError):
        make_rect_polygon(5.0, 1.0, 1.0, 4.0)
    with pytest.raises(ValueError):
        make_rect_polygon(1.0, 1.0, 1.0, 4.0)
    with pytest.raises(ValueError):
        make_rect_polygon(math.nan, 0.0, 2.0, 2.0)

    # Triangle / 5-point / CW / trapezoid / diagonal / non-finite
    with pytest.raises(ValueError):
        polygon_to_rect([Point2D(x=0, y=0), Point2D(x=4, y=0), Point2D(x=4, y=3)])
    with pytest.raises(ValueError):
        polygon_to_rect(list(reversed(make_rect_polygon(0, 0, 4, 3))))
    with pytest.raises(ValueError):
        polygon_to_rect(
            [
                Point2D(x=0, y=0),
                Point2D(x=4, y=0),
                Point2D(x=3, y=3),
                Point2D(x=0, y=3),
            ]
        )
    with pytest.raises(ValueError):
        polygon_to_rect(
            [
                Point2D(x=0, y=0),
                Point2D(x=4, y=1),
                Point2D(x=3, y=5),
                Point2D(x=-1, y=4),
            ]
        )
    with pytest.raises(ValueError):
        polygon_to_rect(
            [
                Point2D.model_construct(x=0.0, y=0.0),
                Point2D.model_construct(x=math.inf, y=0.0),
                Point2D.model_construct(x=math.inf, y=2.0),
                Point2D.model_construct(x=0.0, y=2.0),
            ]
        )


# --- D. Rectangle splitting ---


def test_split_rect_vertical_and_horizontal_preserve_area() -> None:
    rect = Rect(min_x=1.0, min_y=1.0, max_x=9.0, max_y=5.0)
    left, right = split_rect_vertical(rect, 4.02)
    assert left == Rect(min_x=1.0, min_y=1.0, max_x=4.0, max_y=5.0)
    assert right == Rect(min_x=4.0, min_y=1.0, max_x=9.0, max_y=5.0)
    assert rect_area_m2(left) + rect_area_m2(right) == pytest.approx(rect_area_m2(rect))

    bottom, top = split_rect_horizontal(rect, 2.53)
    assert bottom == Rect(min_x=1.0, min_y=1.0, max_x=9.0, max_y=2.55)
    assert top == Rect(min_x=1.0, min_y=2.55, max_x=9.0, max_y=5.0)
    assert rect_area_m2(bottom) + rect_area_m2(top) == pytest.approx(rect_area_m2(rect))

    # Exact unsnapped split when grid_m=None
    u_left, u_right = split_rect_vertical(rect, 3.123, grid_m=None)
    assert u_left.max_x == pytest.approx(3.123)
    assert u_right.min_x == pytest.approx(3.123)

    # Resulting polygons pass Room schema validation
    assert Room(id="r1", type=RoomType.LIVING, name="L", polygon=rect_to_polygon(left)).area_m2 == pytest.approx(12.0)
    assert Room(id="r2", type=RoomType.KITCHEN, name="K", polygon=rect_to_polygon(right)).area_m2 == pytest.approx(20.0)


def test_split_rect_rejects_out_of_bounds_and_snap_collapse() -> None:
    rect = Rect(min_x=1.0, min_y=1.0, max_x=5.0, max_y=5.0)
    for bad in (0.5, 1.0, 5.0, 6.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            split_rect_vertical(rect, bad)
        with pytest.raises(ValueError):
            split_rect_horizontal(rect, bad)

    # Strictly inside before snap, collapses onto boundary after snap
    with pytest.raises(ValueError, match="collapses"):
        split_rect_vertical(rect, 1.01, grid_m=0.05)
    with pytest.raises(ValueError, match="collapses"):
        split_rect_vertical(rect, 4.99, grid_m=0.05)
    with pytest.raises(ValueError, match="collapses"):
        split_rect_horizontal(rect, 1.01, grid_m=0.05)
    with pytest.raises(ValueError, match="collapses"):
        split_rect_horizontal(rect, 4.99, grid_m=0.05)


# --- E. Shared-edge calculation ---


def test_shared_edge_full_partial_and_canonical_orientation() -> None:
    # Full vertical edge (order-independent)
    a = Rect(min_x=1.0, min_y=1.0, max_x=5.0, max_y=5.0)
    b = Rect(min_x=5.0, min_y=1.0, max_x=9.0, max_y=5.0)
    assert shared_edge_segment(a, b) == (Point2D(x=5.0, y=1.0), Point2D(x=5.0, y=5.0))
    assert shared_edge_segment(b, a) == (Point2D(x=5.0, y=1.0), Point2D(x=5.0, y=5.0))

    # Full horizontal edge (order-independent)
    c = Rect(min_x=1.0, min_y=5.0, max_x=5.0, max_y=9.0)
    assert shared_edge_segment(a, c) == (Point2D(x=1.0, y=5.0), Point2D(x=5.0, y=5.0))
    assert shared_edge_segment(c, a) == (Point2D(x=1.0, y=5.0), Point2D(x=5.0, y=5.0))

    # Partial horizontal edge (T-junction)
    wide = Rect(min_x=1.0, min_y=1.0, max_x=9.0, max_y=5.0)
    nw = Rect(min_x=1.0, min_y=5.0, max_x=5.0, max_y=9.0)
    ne = Rect(min_x=5.0, min_y=5.0, max_x=9.0, max_y=9.0)
    assert shared_edge_segment(wide, nw) == (Point2D(x=1.0, y=5.0), Point2D(x=5.0, y=5.0))
    assert shared_edge_segment(wide, ne) == (Point2D(x=5.0, y=5.0), Point2D(x=9.0, y=5.0))

    # Partial vertical edge
    tall = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=10.0)
    mid = Rect(min_x=4.0, min_y=2.0, max_x=7.0, max_y=6.0)
    assert shared_edge_segment(tall, mid) == (Point2D(x=4.0, y=2.0), Point2D(x=4.0, y=6.0))


def test_shared_edge_returns_none_for_corner_gap_and_overlap() -> None:
    a = Rect(min_x=0.0, min_y=0.0, max_x=4.0, max_y=4.0)
    corner = Rect(min_x=4.0, min_y=4.0, max_x=8.0, max_y=8.0)
    gap = Rect(min_x=4.5, min_y=0.0, max_x=8.0, max_y=4.0)
    overlap = Rect(min_x=3.5, min_y=0.0, max_x=8.0, max_y=4.0)

    assert shared_edge_segment(a, corner) is None
    assert shared_edge_segment(a, gap) is None
    assert shared_edge_segment(a, overlap) is None

    with pytest.raises(ValueError):
        shared_edge_segment(a, gap, eps=0.0)


def test_deterministic_repeated_calls() -> None:
    rect = Rect(min_x=1.0, min_y=1.0, max_x=9.0, max_y=7.0)
    first = split_rect_vertical(rect, 4.33)
    second = split_rect_vertical(rect, 4.33)
    assert first == second
    assert shared_edge_segment(*first) == shared_edge_segment(*second)
