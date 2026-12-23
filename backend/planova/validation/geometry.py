"""Pure geometry helpers shared by Planova schema and validation modules.

Tolerance and boundary semantics (all units in metres, ``EPS = 1e-6``):
- Float equality: use ``abs(a - b) <= EPS``, never ``==``.
- 2D containment: ``outer.buffer(EPS).covers(inner)`` — boundary contact counts as inside.
- 2D overlap: ``poly_a.intersection(poly_b).area > EPS`` — edge/corner touch is allowed.
- 1D boundary touch: collinear offset ``<= EPS`` and overlap length ``> EPS`` — corner-only
  contact (zero length) does not count as touching.
- 1D interval fit: ``start >= -EPS`` and ``end <= length + EPS``; adjacent intervals touching
  at endpoints (``curr_start >= prev_end - EPS``) do not overlap.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from shapely.geometry import Point, Polygon, box

if TYPE_CHECKING:
    from planova.schema.common import Point2D, RotationDeg, Size3D

DEFAULT_EPS: float = 1e-6
DEFAULT_DOOR_CLEARANCE_M: float = 0.8
DEFAULT_GRID_M: float = 0.05


def snap_to_grid(value: float, grid_m: float = DEFAULT_GRID_M) -> float:
    """Snap a metre value to the nearest grid multiple."""
    if grid_m <= DEFAULT_EPS:
        raise ValueError("grid_m must be positive.")
    return round(round(value / grid_m) * grid_m, 6)


def signed_area(points: Sequence[Point2D]) -> float:
    """Compute signed area via the shoelace formula (positive for CCW winding)."""
    total = 0.0
    count = len(points)
    for i in range(count):
        a = points[i]
        b = points[(i + 1) % count]
        total += a.x * b.y - b.x * a.y
    return total * 0.5


def polygon_to_shapely(points: Sequence[Point2D]) -> Polygon:
    """Convert a sequence of Point2D vertices into a Shapely Polygon."""
    return Polygon([(pt.x, pt.y) for pt in points])


def polygons_overlap(poly_a: Polygon, poly_b: Polygon, eps: float = DEFAULT_EPS) -> bool:
    """Return True if two 2D polygons share interior area greater than ``eps``."""
    return poly_a.intersection(poly_b).area > eps


def polygon_covers(outer: Polygon, inner: Polygon, eps: float = DEFAULT_EPS) -> bool:
    """Return True if ``inner`` lies inside or on the boundary of ``outer`` within ``eps``."""
    return outer.buffer(eps).covers(inner)


def point_in_polygon(point: Point2D, polygon: Polygon, eps: float = DEFAULT_EPS) -> bool:
    """Return True if ``point`` lies inside or on the boundary of ``polygon`` within ``eps``."""
    return polygon.buffer(eps).covers(Point(point.x, point.y))


def wall_length(start: Point2D, end: Point2D) -> float:
    """Return Euclidean length of a segment between two points in metres."""
    return math.hypot(end.x - start.x, end.y - start.y)


def is_axis_aligned_segment(start: Point2D, end: Point2D, eps: float = DEFAULT_EPS) -> bool:
    """Return True if a segment is horizontal or vertical with length greater than ``eps``."""
    dx = abs(end.x - start.x)
    dy = abs(end.y - start.y)
    return (dx > eps) != (dy > eps)


def segment_touches_polygon_boundary(
    start: Point2D,
    end: Point2D,
    polygon: Sequence[Point2D],
    eps: float = DEFAULT_EPS,
) -> bool:
    """Return True if an axis-aligned segment shares a collinear edge > ``eps`` with a polygon."""
    if len(polygon) < 3:
        return False
    wall_is_horiz = abs(start.y - end.y) <= eps
    wall_is_vert = abs(start.x - end.x) <= eps
    if wall_is_horiz == wall_is_vert:
        return False

    w_min, w_max = (
        (min(start.x, end.x), max(start.x, end.x))
        if wall_is_horiz
        else (min(start.y, end.y), max(start.y, end.y))
    )
    w_const = start.y if wall_is_horiz else start.x

    count = len(polygon)
    for i in range(count):
        a = polygon[i]
        b = polygon[(i + 1) % count]
        edge_is_horiz = abs(a.y - b.y) <= eps
        edge_is_vert = abs(a.x - b.x) <= eps
        if edge_is_horiz != wall_is_horiz or edge_is_vert != wall_is_vert:
            continue
        e_const = a.y if edge_is_horiz else a.x
        if abs(w_const - e_const) > eps:
            continue
        e_min, e_max = (
            (min(a.x, b.x), max(a.x, b.x)) if edge_is_horiz else (min(a.y, b.y), max(a.y, b.y))
        )
        if min(w_max, e_max) - max(w_min, e_min) > eps:
            return True
    return False


def furniture_footprint(position: Point2D, size_m: Size3D, rotation_deg: RotationDeg) -> Polygon:
    """Return the axis-aligned 2D footprint box of a furniture item."""
    if rotation_deg in (0, 180):
        half_w = size_m.width_m * 0.5
        half_d = size_m.depth_m * 0.5
    else:
        half_w = size_m.depth_m * 0.5
        half_d = size_m.width_m * 0.5
    return box(
        position.x - half_w,
        position.y - half_d,
        position.x + half_w,
        position.y + half_d,
    )


def stair_footprint(
    position: Point2D,
    width_m: float,
    run_m: float,
    rotation_deg: RotationDeg,
) -> Polygon:
    """Return the axis-aligned 2D footprint box of a staircase from its corner position."""
    if rotation_deg in (0, 180):
        size_x, size_y = width_m, run_m
    else:
        size_x, size_y = run_m, width_m
    return box(
        position.x,
        position.y,
        position.x + size_x,
        position.y + size_y,
    )


def door_clearance_rect(
    start: Point2D,
    end: Point2D,
    offset_m: float,
    width_m: float,
    room_poly: Polygon,
    clearance_m: float = DEFAULT_DOOR_CLEARANCE_M,
    eps: float = DEFAULT_EPS,
) -> Polygon | None:
    """Build the rectangular clearance zone extending from a door into an adjacent room."""
    length = wall_length(start, end)
    if length <= eps or width_m <= eps or clearance_m <= eps:
        return None
    d1 = offset_m - width_m * 0.5
    d2 = offset_m + width_m * 0.5
    if d1 < -eps or d2 > length + eps:
        return None
    ux = (end.x - start.x) / length
    uy = (end.y - start.y) / length
    nx, ny = -uy, ux

    cx = start.x + ux * offset_m
    cy = start.y + uy * offset_m
    centroid = room_poly.centroid
    dot = (centroid.x - cx) * nx + (centroid.y - cy) * ny
    if abs(dot) <= eps:
        return None
    sign = 1.0 if dot > 0 else -1.0
    in_x, in_y = nx * sign, ny * sign

    p1 = (start.x + ux * d1, start.y + uy * d1)
    p2 = (start.x + ux * d2, start.y + uy * d2)
    p3 = (p2[0] + in_x * clearance_m, p2[1] + in_y * clearance_m)
    p4 = (p1[0] + in_x * clearance_m, p1[1] + in_y * clearance_m)
    return Polygon([p1, p2, p3, p4])


def opening_segment_endpoints(
    start: Point2D,
    end: Point2D,
    offset_m: float,
    width_m: float,
    eps: float = DEFAULT_EPS,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return ``((x1, y1), (x2, y2))`` for an opening if it fits on the wall segment."""
    length = wall_length(start, end)
    if length <= eps or width_m <= eps:
        return None
    d1 = offset_m - width_m * 0.5
    d2 = offset_m + width_m * 0.5
    if d1 < -eps or d2 > length + eps:
        return None
    ux = (end.x - start.x) / length
    uy = (end.y - start.y) / length
    return (
        (start.x + ux * d1, start.y + uy * d1),
        (start.x + ux * d2, start.y + uy * d2),
    )
