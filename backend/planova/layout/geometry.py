"""Deterministic foundational geometry utilities for Planova layout generation.

All stored coordinates and dimensions are in metres (origin bottom-left, x east,
y north). Conversions to/from feet occur only at input/UI boundaries.

Rounding semantics:
- All grid utilities in this module (``snap_point``, ``world_to_grid``,
  ``grid_to_world``, ``split_rect_vertical``, ``split_rect_horizontal``) use
  exact ``Decimal`` arithmetic with ``ROUND_HALF_EVEN`` (round-half-to-even /
  banker's rounding) to avoid binary floating-point drift on half-grid values
  such as ``0.15 / 0.05`` or ``0.25 / 0.5``.
- Exact half-grid examples (cell ``0.5``): ``0.25 -> 0``, ``0.75 -> 2``,
  ``-0.25 -> 0``, ``-0.75 -> -2``.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from shapely.geometry import box

from planova.schema.common import EPS, Point2D, Rect
from planova.validation.geometry import (
    DEFAULT_EPS,
    DEFAULT_GRID_M,
    is_axis_aligned_segment,
    polygon_to_shapely,
    polygons_overlap,
    signed_area,
)

METRES_PER_FOOT: float = 0.3048


def _require_finite(value: float, name: str) -> float:
    """Validate that a numeric value is finite and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_positive_step(value: float, name: str) -> float:
    """Validate that a grid or cell step is finite and strictly greater than EPS."""
    num = _require_finite(value, name)
    if num <= EPS:
        raise ValueError(f"{name} must be positive (> {EPS}), got {value!r}.")
    return num


def _require_valid_point(point: Point2D, name: str = "point") -> None:
    """Validate that a Point2D contains finite coordinates."""
    _require_finite(point.x, f"{name}.x")
    _require_finite(point.y, f"{name}.y")


def _require_valid_rect(rect: Rect, name: str = "rect") -> None:
    """Validate that a Rect has finite bounds and strictly positive extent."""
    min_x = _require_finite(rect.min_x, f"{name}.min_x")
    min_y = _require_finite(rect.min_y, f"{name}.min_y")
    max_x = _require_finite(rect.max_x, f"{name}.max_x")
    max_y = _require_finite(rect.max_y, f"{name}.max_y")
    if max_x <= min_x + EPS:
        raise ValueError(f"{name} max_x must be greater than min_x.")
    if max_y <= min_y + EPS:
        raise ValueError(f"{name} max_y must be greater than min_y.")


# --- Unit conversions ---


def ft_to_m(feet: float) -> float:
    """Convert feet to metres using exact factor 0.3048 (signed values allowed)."""
    return _require_finite(feet, "feet") * METRES_PER_FOOT


def m_to_ft(metres: float) -> float:
    """Convert metres to feet using exact factor 0.3048 (signed values allowed)."""
    return _require_finite(metres, "metres") / METRES_PER_FOOT


# --- Grid operations ---


def _round_half_to_even(value: float, origin: float, cell_m: float) -> int:
    """Compute integer grid index using exact Decimal ROUND_HALF_EVEN."""
    offset = Decimal(str(value)) - Decimal(str(origin))
    quotient = offset / Decimal(str(cell_m))
    return int(quotient.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def _grid_index_to_world_coord(index: int, origin: float, cell_m: float) -> float:
    """Convert an integer grid index to an exact Decimal-derived float coordinate."""
    coord = float(Decimal(str(origin)) + Decimal(index) * Decimal(str(cell_m)))
    return 0.0 if coord == 0.0 else coord


def _snap_scalar(value: float, grid_m: float) -> float:
    """Snap a scalar coordinate using exact Decimal ROUND_HALF_EVEN."""
    index = _round_half_to_even(value, 0.0, grid_m)
    return _grid_index_to_world_coord(index, 0.0, grid_m)


def snap_point(point: Point2D, grid_m: float = DEFAULT_GRID_M) -> Point2D:
    """Snap a Point2D to the global ``(0, 0)`` grid using exact Decimal ROUND_HALF_EVEN.

    For snapping relative to an arbitrary origin, use
    ``grid_to_world(*world_to_grid(point, origin, cell_m), origin, cell_m)``.
    """
    _require_valid_point(point)
    step = _require_positive_step(grid_m, "grid_m")
    return Point2D(
        x=_snap_scalar(point.x, step),
        y=_snap_scalar(point.y, step),
    )


def grid_to_world(gx: int, gy: int, origin: Point2D, cell_m: float) -> Point2D:
    """Convert integer grid indices ``(gx, gy)`` to world coordinates in metres."""
    if isinstance(gx, bool) or not isinstance(gx, int):
        raise ValueError(f"gx must be an int, got {gx!r}.")
    if isinstance(gy, bool) or not isinstance(gy, int):
        raise ValueError(f"gy must be an int, got {gy!r}.")
    _require_valid_point(origin, "origin")
    step = _require_positive_step(cell_m, "cell_m")
    return Point2D(
        x=_grid_index_to_world_coord(gx, origin.x, step),
        y=_grid_index_to_world_coord(gy, origin.y, step),
    )


def world_to_grid(point: Point2D, origin: Point2D, cell_m: float) -> tuple[int, int]:
    """Convert world coordinates in metres to integer grid indices.

    Uses exact ``Decimal`` ``ROUND_HALF_EVEN`` (round-half-to-even / banker's
    rounding) to match ``snap_point`` and avoid binary floating-point drift.
    """
    _require_valid_point(point)
    _require_valid_point(origin, "origin")
    step = _require_positive_step(cell_m, "cell_m")
    return (
        _round_half_to_even(point.x, origin.x, step),
        _round_half_to_even(point.y, origin.y, step),
    )


# --- Rectangle construction ---


def make_rect_polygon(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> list[Point2D]:
    """Build a 4-corner counter-clockwise axis-aligned rectangle polygon."""
    x0 = _require_finite(min_x, "min_x")
    y0 = _require_finite(min_y, "min_y")
    x1 = _require_finite(max_x, "max_x")
    y1 = _require_finite(max_y, "max_y")
    if x1 <= x0 + EPS:
        raise ValueError(f"max_x ({x1}) must be greater than min_x ({x0}).")
    if y1 <= y0 + EPS:
        raise ValueError(f"max_y ({y1}) must be greater than min_y ({y0}).")
    return [
        Point2D(x=x0, y=y0),
        Point2D(x=x1, y=y0),
        Point2D(x=x1, y=y1),
        Point2D(x=x0, y=y1),
    ]


def rect_to_polygon(rect: Rect) -> list[Point2D]:
    """Convert a Rect into a 4-corner CCW list of Point2D vertices."""
    _require_valid_rect(rect)
    return make_rect_polygon(rect.min_x, rect.min_y, rect.max_x, rect.max_y)


def polygon_to_rect(polygon: Sequence[Point2D]) -> Rect:
    """Convert a valid 4-corner CCW axis-aligned rectangular polygon to a Rect.

    Raises ``ValueError`` for non-rectangular, non-axis-aligned, clockwise,
    non-finite, or degenerate polygons instead of modifying them silently.
    """
    if len(polygon) != 4:
        raise ValueError(f"Rectangular polygon must have exactly 4 corners, got {len(polygon)}.")
    for idx, pt in enumerate(polygon):
        _require_valid_point(pt, f"polygon[{idx}]")
    if signed_area(polygon) <= EPS:
        raise ValueError("Rectangular polygon must be counter-clockwise with positive area.")
    for i in range(4):
        a = polygon[i]
        b = polygon[(i + 1) % 4]
        if not is_axis_aligned_segment(a, b, eps=EPS):
            raise ValueError("Rectangular polygon edges must be axis-aligned with positive length.")
    poly = polygon_to_shapely(polygon)
    min_x, min_y, max_x, max_y = poly.bounds
    if not poly.is_valid or abs(poly.area - (max_x - min_x) * (max_y - min_y)) > EPS:
        raise ValueError("Polygon does not form a valid axis-aligned rectangle.")
    return Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)


def rect_dimensions(rect: Rect) -> tuple[float, float]:
    """Return ``(width_m, length_m)`` of a valid Rect in metres."""
    _require_valid_rect(rect)
    return (rect.max_x - rect.min_x, rect.max_y - rect.min_y)


def rect_area_m2(rect: Rect) -> float:
    """Return area of a valid Rect in square metres."""
    width_m, length_m = rect_dimensions(rect)
    return width_m * length_m


def inset_rect(rect: Rect, margin_m: float) -> Rect:
    """Shrink a Rect inward on all four sides by ``margin_m`` metres."""
    _require_valid_rect(rect)
    margin = _require_finite(margin_m, "margin_m")
    if margin < 0.0:
        raise ValueError(f"margin_m must be non-negative, got {margin_m!r}.")
    min_x = rect.min_x + margin
    min_y = rect.min_y + margin
    max_x = rect.max_x - margin
    max_y = rect.max_y - margin
    if max_x <= min_x + EPS or max_y <= min_y + EPS:
        raise ValueError(
            f"margin_m ({margin}) collapses rect ({rect.max_x - rect.min_x:.3f} x "
            f"{rect.max_y - rect.min_y:.3f} m)."
        )
    return Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)


# --- Rectangle splitting ---


def split_rect_vertical(
    rect: Rect,
    split_x: float,
    grid_m: float | None = DEFAULT_GRID_M,
) -> tuple[Rect, Rect]:
    """Split a Rect along a vertical line at ``x = split_x`` into ``(left, right)``."""
    _require_valid_rect(rect)
    raw_x = _require_finite(split_x, "split_x")
    if raw_x <= rect.min_x + EPS or raw_x >= rect.max_x - EPS:
        raise ValueError(
            f"split_x ({raw_x}) must lie strictly inside ({rect.min_x}, {rect.max_x})."
        )
    cut_x = _snap_scalar(raw_x, _require_positive_step(grid_m, "grid_m")) if grid_m is not None else raw_x
    if cut_x <= rect.min_x + EPS or cut_x >= rect.max_x - EPS:
        raise ValueError(
            f"Snapped split_x ({cut_x}) collapses onto rect boundary ({rect.min_x}, {rect.max_x})."
        )
    return (
        Rect(min_x=rect.min_x, min_y=rect.min_y, max_x=cut_x, max_y=rect.max_y),
        Rect(min_x=cut_x, min_y=rect.min_y, max_x=rect.max_x, max_y=rect.max_y),
    )


def split_rect_horizontal(
    rect: Rect,
    split_y: float,
    grid_m: float | None = DEFAULT_GRID_M,
) -> tuple[Rect, Rect]:
    """Split a Rect along a horizontal line at ``y = split_y`` into ``(bottom, top)``."""
    _require_valid_rect(rect)
    raw_y = _require_finite(split_y, "split_y")
    if raw_y <= rect.min_y + EPS or raw_y >= rect.max_y - EPS:
        raise ValueError(
            f"split_y ({raw_y}) must lie strictly inside ({rect.min_y}, {rect.max_y})."
        )
    cut_y = _snap_scalar(raw_y, _require_positive_step(grid_m, "grid_m")) if grid_m is not None else raw_y
    if cut_y <= rect.min_y + EPS or cut_y >= rect.max_y - EPS:
        raise ValueError(
            f"Snapped split_y ({cut_y}) collapses onto rect boundary ({rect.min_y}, {rect.max_y})."
        )
    return (
        Rect(min_x=rect.min_x, min_y=rect.min_y, max_x=rect.max_x, max_y=cut_y),
        Rect(min_x=rect.min_x, min_y=cut_y, max_x=rect.max_x, max_y=rect.max_y),
    )


# --- Shared-edge calculation ---


def shared_edge_segment(
    rect_a: Rect,
    rect_b: Rect,
    eps: float = DEFAULT_EPS,
) -> tuple[Point2D, Point2D] | None:
    """Return the canonical shared edge segment between two touching Rects, or None.

    Returns ``(start, end)`` oriented left→right for horizontal edges and
    bottom→top for vertical edges. Returns ``None`` for corner-only contact,
    gaps, or overlapping interiors.
    """
    _require_valid_rect(rect_a, "rect_a")
    _require_valid_rect(rect_b, "rect_b", )
    tol = _require_finite(eps, "eps")
    if tol <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps!r}.")

    box_a = box(rect_a.min_x, rect_a.min_y, rect_a.max_x, rect_a.max_y)
    box_b = box(rect_b.min_x, rect_b.min_y, rect_b.max_x, rect_b.max_y)
    if polygons_overlap(box_a, box_b, eps=tol):
        return None

    # Horizontal shared edge (a below b, or b below a)
    if abs(rect_a.max_y - rect_b.min_y) <= tol:
        shared_y = (rect_a.max_y + rect_b.min_y) * 0.5
        x0 = max(rect_a.min_x, rect_b.min_x)
        x1 = min(rect_a.max_x, rect_b.max_x)
        if x1 - x0 > tol:
            return (Point2D(x=x0, y=shared_y), Point2D(x=x1, y=shared_y))
    elif abs(rect_b.max_y - rect_a.min_y) <= tol:
        shared_y = (rect_b.max_y + rect_a.min_y) * 0.5
        x0 = max(rect_a.min_x, rect_b.min_x)
        x1 = min(rect_a.max_x, rect_b.max_x)
        if x1 - x0 > tol:
            return (Point2D(x=x0, y=shared_y), Point2D(x=x1, y=shared_y))

    # Vertical shared edge (a left of b, or b left of a)
    if abs(rect_a.max_x - rect_b.min_x) <= tol:
        shared_x = (rect_a.max_x + rect_b.min_x) * 0.5
        y0 = max(rect_a.min_y, rect_b.min_y)
        y1 = min(rect_a.max_y, rect_b.max_y)
        if y1 - y0 > tol:
            return (Point2D(x=shared_x, y=y0), Point2D(x=shared_x, y=y1))
    elif abs(rect_b.max_x - rect_a.min_x) <= tol:
        shared_x = (rect_b.max_x + rect_a.min_x) * 0.5
        y0 = max(rect_a.min_y, rect_b.min_y)
        y1 = min(rect_a.max_y, rect_b.max_y)
        if y1 - y0 > tol:
            return (Point2D(x=shared_x, y=y0), Point2D(x=shared_x, y=y1))

    return None
