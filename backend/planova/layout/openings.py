"""Deterministic door and window placement on existing Planova Wall objects.

Conventions:
- ``offset_m`` is always measured from ``wall.start`` towards ``wall.end``
  to the opening **centre** (supporting horizontal, vertical, and reversed walls).
- Endpoint geometry is delegated directly to
  ``planova.validation.geometry.opening_segment_endpoints``.
- Auto-placed openings are centered exactly in the selected interval without
  grid snapping.
- ``DEFAULT_EDGE_MARGIN_M = 0.1`` and ``DEFAULT_OPENING_GAP_M = 0.0`` are
  generation defaults, not regulatory rules.
- Input ``Wall``, ``Door``, and ``Window`` instances are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence, Set as AbstractSet

from planova.schema.building import Door, Wall, Window
from planova.schema.common import DoorSwing
from planova.validation.geometry import (
    DEFAULT_EPS,
    is_axis_aligned_segment,
    opening_segment_endpoints,
    wall_length,
)

DEFAULT_EDGE_MARGIN_M: float = 0.1
DEFAULT_OPENING_GAP_M: float = 0.0


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_positive_finite(value: float, name: str) -> float:
    num = _require_finite(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {value!r}.")
    return num


def _require_non_negative_finite(value: float, name: str) -> float:
    num = _require_finite(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return num


def _validate_wall(wall: Wall, eps: float) -> float:
    """Validate wall geometry and return its length in metres."""
    sx = _require_finite(wall.start.x, "wall.start.x")
    sy = _require_finite(wall.start.y, "wall.start.y")
    ex = _require_finite(wall.end.x, "wall.end.x")
    ey = _require_finite(wall.end.y, "wall.end.y")
    if math.hypot(ex - sx, ey - sy) <= eps:
        raise ValueError(f"Wall {wall.id!r} must have length greater than eps.")
    if not is_axis_aligned_segment(wall.start, wall.end, eps=eps):
        raise ValueError(f"Wall {wall.id!r} must be axis-aligned.")
    return wall_length(wall.start, wall.end)


def _validate_existing_openings(
    wall: Wall,
    length: float,
    existing_openings: Sequence[Door | Window],
    eps: float,
) -> tuple[list[tuple[float, float]], set[str]]:
    """Validate hosted openings on ``wall`` and return raw occupied intervals and IDs."""
    seen_ids: set[str] = set()
    raw_intervals: list[tuple[float, float, str]] = []

    for opening in existing_openings:
        if not isinstance(opening.id, str) or not opening.id.strip():
            raise ValueError(f"Existing opening ID must be non-empty, got {opening.id!r}.")
        if opening.id in seen_ids:
            raise ValueError(f"Duplicate existing opening ID {opening.id!r} on wall {wall.id!r}.")
        if opening.wall_id != wall.id:
            raise ValueError(
                f"Existing opening {opening.id!r} belongs to wall {opening.wall_id!r}, "
                f"expected {wall.id!r}."
            )
        seen_ids.add(opening.id)

        off = _require_non_negative_finite(opening.offset_m, f"{opening.id}.offset_m")
        wid = _require_finite(opening.width_m, f"{opening.id}.width_m")
        if wid <= eps:
            raise ValueError(f"Existing opening {opening.id!r} width must be greater than eps.")
        start_m = off - wid * 0.5
        end_m = off + wid * 0.5
        if start_m < -eps or end_m > length + eps:
            raise ValueError(
                f"Existing opening {opening.id!r} does not fit on wall {wall.id!r} "
                f"(length {length:.3f} m)."
            )
        raw_intervals.append((start_m, end_m, opening.id))

    raw_intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    for idx in range(1, len(raw_intervals)):
        prev_end, prev_id = raw_intervals[idx - 1][1], raw_intervals[idx - 1][2]
        curr_start, curr_id = raw_intervals[idx][0], raw_intervals[idx][2]
        if curr_start < prev_end - eps:
            raise ValueError(
                f"Existing openings {prev_id!r} and {curr_id!r} overlap on wall {wall.id!r}."
            )

    return [(s, e) for s, e, _ in raw_intervals], seen_ids


def available_wall_intervals(
    wall: Wall,
    existing_openings: Sequence[Door | Window] = (),
    *,
    edge_margin_m: float = DEFAULT_EDGE_MARGIN_M,
    gap_m: float = DEFAULT_OPENING_GAP_M,
    eps: float = DEFAULT_EPS,
) -> list[tuple[float, float]]:
    """Return sorted free ``(start_m, end_m)`` intervals along ``wall`` from ``wall.start``."""
    tol = _require_positive_finite(eps, "eps")
    margin = _require_non_negative_finite(edge_margin_m, "edge_margin_m")
    gap = _require_non_negative_finite(gap_m, "gap_m")
    length = _validate_wall(wall, tol)

    raw_occupied, _ = _validate_existing_openings(wall, length, existing_openings, tol)

    usable_start = margin
    usable_end = length - margin
    if usable_end - usable_start <= tol:
        return []

    if not raw_occupied:
        return [(usable_start, usable_end)]

    expanded = sorted((s - gap, e + gap) for s, e in raw_occupied)
    merged: list[tuple[float, float]] = [expanded[0]]
    for start_m, end_m in expanded[1:]:
        prev_start, prev_end = merged[-1]
        if start_m <= prev_end + tol:
            merged[-1] = (prev_start, max(prev_end, end_m))
        else:
            merged.append((start_m, end_m))

    free: list[tuple[float, float]] = []
    cursor = usable_start
    for occ_start, occ_end in merged:
        if occ_end <= cursor + tol:
            continue
        if occ_start >= usable_end - tol:
            break
        if occ_start - cursor > tol:
            free.append((cursor, min(occ_start, usable_end)))
        cursor = max(cursor, occ_end)
        if cursor >= usable_end - tol:
            break

    if usable_end - cursor > tol:
        free.append((cursor, usable_end))

    return free


def _choose_opening_offset(
    wall: Wall,
    *,
    opening_id: str,
    width_m: float,
    existing_openings: Sequence[Door | Window],
    offset_m: float | None,
    edge_margin_m: float,
    gap_m: float,
    reserved_ids: AbstractSet[str],
    eps: float,
) -> float | None:
    """Validate inputs and return a valid centre offset on ``wall``, or ``None`` if infeasible."""
    tol = _require_positive_finite(eps, "eps")
    if not isinstance(opening_id, str) or not opening_id.strip():
        raise ValueError(f"Opening ID must be non-empty, got {opening_id!r}.")
    width = _require_finite(width_m, "width_m")
    if width <= tol:
        raise ValueError(f"width_m must be greater than eps, got {width_m!r}.")
    if opening_id in reserved_ids:
        raise ValueError(f"Opening ID {opening_id!r} collides with reserved_ids.")

    free = available_wall_intervals(
        wall,
        existing_openings,
        edge_margin_m=edge_margin_m,
        gap_m=gap_m,
        eps=tol,
    )
    if any(op.id == opening_id for op in existing_openings):
        raise ValueError(f"Opening ID {opening_id!r} already exists on wall {wall.id!r}.")

    if offset_m is not None:
        chosen = _require_non_negative_finite(offset_m, "offset_m")
        req_start = chosen - width * 0.5
        req_end = chosen + width * 0.5
        fits = any(lo - tol <= req_start and req_end <= hi + tol for lo, hi in free)
        if not fits:
            return None
    else:
        candidates = [(lo, hi) for lo, hi in free if (hi - lo) >= width - tol]
        if not candidates:
            return None
        # Widest interval (within eps tolerance); tie-break by lowest midpoint (closest to wall.start).
        max_width = max(hi - lo for lo, hi in candidates)
        widest = [(lo, hi) for lo, hi in candidates if (hi - lo) >= max_width - tol]
        best_lo, best_hi = min(widest, key=lambda iv: (iv[0] + iv[1]) * 0.5)
        chosen = (best_lo + best_hi) * 0.5

    if opening_segment_endpoints(wall.start, wall.end, chosen, width, eps=tol) is None:
        return None
    return chosen


def place_door_on_wall(
    wall: Wall,
    *,
    door_id: str,
    width_m: float,
    height_m: float,
    swing: DoorSwing,
    opens_into_room_id: str | None = None,
    existing_openings: Sequence[Door | Window] = (),
    offset_m: float | None = None,
    floor_height_m: float | None = None,
    edge_margin_m: float = DEFAULT_EDGE_MARGIN_M,
    gap_m: float = DEFAULT_OPENING_GAP_M,
    reserved_ids: AbstractSet[str] = frozenset(),
    eps: float = DEFAULT_EPS,
) -> Door | None:
    """Place a ``Door`` on ``wall`` using explicit or widest-interval centered placement."""
    tol = _require_positive_finite(eps, "eps")
    height = _require_finite(height_m, "height_m")
    if height <= tol:
        raise ValueError(f"height_m must be greater than eps, got {height_m!r}.")
    try:
        validated_swing = DoorSwing(swing)
    except ValueError as exc:
        raise ValueError(f"Invalid door swing: {swing!r}.") from exc
    if floor_height_m is not None:
        floor_h = _require_positive_finite(floor_height_m, "floor_height_m")
        if height > floor_h + tol:
            raise ValueError(
                f"Door height ({height} m) exceeds floor height ({floor_h} m)."
            )
    if opens_into_room_id is not None and opens_into_room_id not in wall.room_ids:
        raise ValueError(
            f"opens_into_room_id {opens_into_room_id!r} is not in wall {wall.id!r} room_ids."
        )

    chosen_offset = _choose_opening_offset(
        wall,
        opening_id=door_id,
        width_m=width_m,
        existing_openings=existing_openings,
        offset_m=offset_m,
        edge_margin_m=edge_margin_m,
        gap_m=gap_m,
        reserved_ids=reserved_ids,
        eps=tol,
    )
    if chosen_offset is None:
        return None
    return Door(
        id=door_id,
        wall_id=wall.id,
        offset_m=chosen_offset,
        width_m=float(width_m),
        height_m=height,
        swing=validated_swing,
        opens_into_room_id=opens_into_room_id,
    )


def place_window_on_wall(
    wall: Wall,
    *,
    window_id: str,
    width_m: float,
    height_m: float,
    sill_height_m: float,
    existing_openings: Sequence[Door | Window] = (),
    offset_m: float | None = None,
    floor_height_m: float | None = None,
    edge_margin_m: float = DEFAULT_EDGE_MARGIN_M,
    gap_m: float = DEFAULT_OPENING_GAP_M,
    reserved_ids: AbstractSet[str] = frozenset(),
    eps: float = DEFAULT_EPS,
) -> Window | None:
    """Place a ``Window`` on ``wall`` using explicit or widest-interval centered placement."""
    tol = _require_positive_finite(eps, "eps")
    height = _require_finite(height_m, "height_m")
    if height <= tol:
        raise ValueError(f"height_m must be greater than eps, got {height_m!r}.")
    sill = _require_non_negative_finite(sill_height_m, "sill_height_m")
    if floor_height_m is not None:
        floor_h = _require_positive_finite(floor_height_m, "floor_height_m")
        if sill + height > floor_h + tol:
            raise ValueError(
                f"Window sill ({sill} m) + height ({height} m) exceeds floor height ({floor_h} m)."
            )

    chosen_offset = _choose_opening_offset(
        wall,
        opening_id=window_id,
        width_m=width_m,
        existing_openings=existing_openings,
        offset_m=offset_m,
        edge_margin_m=edge_margin_m,
        gap_m=gap_m,
        reserved_ids=reserved_ids,
        eps=tol,
    )
    if chosen_offset is None:
        return None
    return Window(
        id=window_id,
        wall_id=wall.id,
        offset_m=chosen_offset,
        width_m=float(width_m),
        height_m=height,
        sill_height_m=sill,
    )


def attach_opening_to_wall(wall: Wall, opening: Door | Window) -> Wall:
    """Return a copy of ``wall`` with ``opening.id`` added to sorted, deduplicated ``opening_ids``."""
    if not isinstance(opening.id, str) or not opening.id.strip():
        raise ValueError(f"Opening ID must be non-empty, got {opening.id!r}.")
    if opening.wall_id != wall.id:
        raise ValueError(
            f"Opening {opening.id!r} references wall {opening.wall_id!r}, expected {wall.id!r}."
        )
    if opening.id in wall.opening_ids:
        raise ValueError(f"Opening {opening.id!r} is already attached to wall {wall.id!r}.")
    updated_ids = sorted({*wall.opening_ids, opening.id})
    return wall.model_copy(update={"opening_ids": updated_ids})
