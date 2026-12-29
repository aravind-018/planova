"""Deterministic single-floor rectangular room placement engine for Planova.

Algorithm: **Constraint-Guided Guillotine Binary Subdivision with Deterministic
Backtracking**.

Why this approach:
- Matches Planova's axis-aligned rectangular room schema by construction.
- Produces zero-overlap, boundary-contained layouts with clean shared edges
  suitable for ``extract_atomic_walls()`` and ``openings.py``.
- Reuses ``split_rect_vertical()`` / ``split_rect_horizontal()`` for cuts and
  ``evaluate_floor_layout()`` as the single source of truth for hard/soft
  constraint feasibility and penalty scoring.
- Never relaxes hard constraints silently: if no feasible layout is found,
  returns a structured ``PlacementResult(success=False, floor_layout=None, ...)``
  with explicit failure reasons.

Pipeline separation:
1. Input validation & preflight feasibility checks.
2. Canonical room ordering & adjacency-aware bipartition candidate generation.
3. Exact per-cell room fitting (rotation ``0``/``90``, fill-to-cell or
   target/separated sizing to support residual space and ``SeparationConstraint``).
4. Constraint evaluation via ``evaluate_floor_layout()``.
5. Deterministic candidate scoring (soft penalty, target-area error, residual
   area, canonical coordinate tie-break).
6. Bounded backtracking up to ``max_candidates``.
7. Final validated ``FloorLayout`` construction inside ``PlacementResult``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import Field

from planova.layout.constraints import (
    ConstraintKind,
    ConstraintPriority,
    LayoutConstraintSet,
    LayoutEvaluation,
    evaluate_floor_layout,
)
from planova.layout.geometry import (
    DEFAULT_GRID_M,
    rect_area_m2,
    rect_dimensions,
    split_rect_horizontal,
    split_rect_vertical,
)
from planova.layout.models import (
    FloorLayout,
    PlacedRoom,
    RoomSpec,
    _reject_bool_int,
    _reject_bool_non_finite,
    _require_non_blank,
)
from planova.schema.common import Direction, PlanovaModel, Rect, RotationDeg
from planova.validation.geometry import DEFAULT_EPS

DEFAULT_MAX_CANDIDATES: int = 256


class PlacementFailureReason(str, Enum):
    """Machine-readable reason explaining why room placement failed."""

    EMPTY_ROOMS = "empty_rooms"
    TOTAL_MIN_AREA_EXCEEDS_BOUNDARY = "total_min_area_exceeds_boundary"
    ROOM_EXCEEDS_BOUNDARY = "room_exceeds_boundary"
    FLOOR_RESTRICTION_VIOLATION = "floor_restriction_violation"
    CONTRADICTORY_CONSTRAINTS = "contradictory_constraints"
    HARD_CONSTRAINT_VIOLATION = "hard_constraint_violation"
    SEARCH_LIMIT_EXCEEDED = "search_limit_exceeded"


class PlacementResult(PlanovaModel):
    """Structured outcome of single-floor room placement."""

    success: bool
    floor_layout: FloorLayout | None = None
    evaluation: LayoutEvaluation | None = None
    failure_reasons: tuple[PlacementFailureReason, ...] = ()
    messages: tuple[str, ...] = ()
    score: float | None = Field(default=None, ge=0)
    residual_area_m2: float = Field(default=0.0, ge=0)
    candidates_evaluated: int = Field(default=0, ge=0)
    search_truncated: bool = False


# --- 1. Input validation & preflight checks ---


def _validate_inputs(
    boundary: Rect,
    room_specs: Sequence[RoomSpec],
    constraint_set: LayoutConstraintSet,
    *,
    floor_level: int,
    floor_id: str | None,
    grid_m: float | None,
    max_candidates: int,
    eps: float,
) -> tuple[float, float | None, int, int]:
    tol = _reject_bool_non_finite(eps, "eps")
    if tol <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps!r}.")

    snap_step: float | None = None
    if grid_m is not None:
        snap_step = _reject_bool_non_finite(grid_m, "grid_m")
        if snap_step <= tol:
            raise ValueError(f"grid_m must be greater than eps ({tol}), got {grid_m!r}.")

    limit = _reject_bool_int(max_candidates, "max_candidates")
    if limit < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates!r}.")

    level = _reject_bool_int(floor_level, "floor_level")
    if level < 0:
        raise ValueError(f"floor_level must be >= 0, got {floor_level!r}.")

    if floor_id is not None:
        _require_non_blank(floor_id, "floor_id")

    for name in ("min_x", "min_y", "max_x", "max_y"):
        _reject_bool_non_finite(getattr(boundary, name), f"boundary.{name}")

    seen_ids: set[str] = set()
    constraint_spec_ids = {spec.id for spec in constraint_set.room_specs}
    for spec in room_specs:
        if spec.id in seen_ids:
            raise ValueError(f"Duplicate RoomSpec ID {spec.id!r}.")
        seen_ids.add(spec.id)
        if spec.id not in constraint_spec_ids:
            raise ValueError(
                f"RoomSpec {spec.id!r} is missing from constraint_set.room_specs."
            )

    return tol, snap_step, limit, level


def _spec_target_area(spec: RoomSpec) -> float:
    """Return deterministic target area for proportional subdivision."""
    if spec.area.target_m2 is not None:
        return spec.area.target_m2
    if spec.area.max_m2 is not None:
        return (spec.area.min_m2 + spec.area.max_m2) * 0.5
    return max(spec.area.min_m2, spec.width.min_m * spec.length.min_m)


def _spec_min_effective_area(spec: RoomSpec) -> float:
    return max(spec.area.min_m2, spec.width.min_m * spec.length.min_m)


def _spec_min_side(spec: RoomSpec) -> float:
    return min(spec.width.min_m, spec.length.min_m)


def _spec_max_side(spec: RoomSpec) -> float | None:
    if spec.width.max_m is None or spec.length.max_m is None:
        return None
    return max(spec.width.max_m, spec.length.max_m)


def _room_fits_rect_dims(spec: RoomSpec, rect_w: float, rect_h: float, tol: float) -> bool:
    """Return True if ``spec`` minimum area/dims can fit inside ``rect_w x rect_h``."""
    if rect_w * rect_h < spec.area.min_m2 - tol:
        return False
    fit_0 = rect_w >= spec.width.min_m - tol and rect_h >= spec.length.min_m - tol
    fit_90 = rect_w >= spec.length.min_m - tol and rect_h >= spec.width.min_m - tol
    return fit_0 or fit_90


def _preflight_checks(
    boundary: Rect,
    specs: Sequence[RoomSpec],
    constraint_set: LayoutConstraintSet,
    floor_level: int,
    tol: float,
) -> tuple[list[PlacementFailureReason], list[str]]:
    reasons: list[PlacementFailureReason] = []
    messages: list[str] = []

    if not specs:
        return (
            [PlacementFailureReason.EMPTY_ROOMS],
            ["No room specifications were supplied for placement."],
        )

    bw, bh = rect_dimensions(boundary)
    b_area = rect_area_m2(boundary)

    total_min_area = math.fsum(_spec_min_effective_area(spec) for spec in specs)
    if total_min_area > b_area + tol:
        reasons.append(PlacementFailureReason.TOTAL_MIN_AREA_EXCEEDS_BOUNDARY)
        messages.append(
            f"Total minimum room area ({total_min_area:.3f} m2) exceeds boundary area "
            f"({b_area:.3f} m2)."
        )

    for spec in specs:
        if not _room_fits_rect_dims(spec, bw, bh, tol):
            if PlacementFailureReason.ROOM_EXCEEDS_BOUNDARY not in reasons:
                reasons.append(PlacementFailureReason.ROOM_EXCEEDS_BOUNDARY)
            messages.append(
                f"Room {spec.id!r} minimum dimensions/area cannot fit inside boundary "
                f"({bw:.3f} x {bh:.3f} m)."
            )

        if spec.floor_locked and spec.floor_level is not None and spec.floor_level != floor_level:
            if PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION not in reasons:
                reasons.append(PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION)
            messages.append(
                f"Room {spec.id!r} is locked to floor {spec.floor_level}, not {floor_level}."
            )

    spec_map = {spec.id: spec for spec in specs}
    for fr in constraint_set.floor_restrictions:
        if (
            fr.priority == ConstraintPriority.HARD
            and fr.room_id in spec_map
            and floor_level not in fr.allowed_levels
        ):
            if PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION not in reasons:
                reasons.append(PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION)
            messages.append(
                f"Room {fr.room_id!r} HARD floor restriction {list(fr.allowed_levels)} "
                f"excludes floor {floor_level}."
            )

    # Check impossible HARD adjacency edge lengths against max room dimensions.
    for adj in constraint_set.adjacencies:
        if adj.priority != ConstraintPriority.HARD:
            continue
        sa = spec_map.get(adj.room_a_id)
        sb = spec_map.get(adj.room_b_id)
        if sa is None or sb is None or adj.min_shared_edge_m <= tol:
            continue
        max_a = _spec_max_side(sa)
        max_b = _spec_max_side(sb)
        if (max_a is not None and adj.min_shared_edge_m > max_a + tol) or (
            max_b is not None and adj.min_shared_edge_m > max_b + tol
        ):
            if PlacementFailureReason.CONTRADICTORY_CONSTRAINTS not in reasons:
                reasons.append(PlacementFailureReason.CONTRADICTORY_CONSTRAINTS)
            messages.append(
                f"HARD adjacency between {sa.id!r} and {sb.id!r} requires shared edge "
                f"{adj.min_shared_edge_m:.3f} m exceeding room maximum dimension."
            )

    # Check HARD adjacency + HARD separation on same pair (defensive beyond model validator).
    hard_adj_pairs = {
        a.pair_key()
        for a in constraint_set.adjacencies
        if a.priority == ConstraintPriority.HARD
        and a.room_a_id in spec_map
        and a.room_b_id in spec_map
    }
    for sep in constraint_set.separations:
        if sep.priority == ConstraintPriority.HARD and sep.pair_key() in hard_adj_pairs:
            if PlacementFailureReason.CONTRADICTORY_CONSTRAINTS not in reasons:
                reasons.append(PlacementFailureReason.CONTRADICTORY_CONSTRAINTS)
            messages.append(
                f"Contradictory HARD adjacency and separation constraints for {sep.pair_key()}."
            )

    return reasons, messages


# --- 2. Room fitting inside an allocated rectangular cell ---


def _anchor_within_cell(
    cell: Rect,
    w: float,
    h: float,
    direction: Direction | None,
    corner_bias: tuple[str, str],
) -> Rect:
    """Position a ``w x h`` rect inside ``cell`` according to direction or corner bias."""
    x_mode, y_mode = corner_bias
    if direction == Direction.WEST:
        x_mode = "min"
    elif direction == Direction.EAST:
        x_mode = "max"
    elif direction == Direction.SOUTH:
        y_mode = "min"
    elif direction == Direction.NORTH:
        y_mode = "max"

    if x_mode == "max":
        min_x, max_x = cell.max_x - w, cell.max_x
    else:
        min_x, max_x = cell.min_x, cell.min_x + w

    if y_mode == "max":
        min_y, max_y = cell.max_y - h, cell.max_y
    else:
        min_y, max_y = cell.min_y, cell.min_y + h

    return Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)


def _fit_room_in_cell(
    spec: RoomSpec,
    cell: Rect,
    *,
    floor_level: int,
    floor_id: str | None,
    mode: str,
    corner_bias: tuple[str, str],
    tol: float,
) -> PlacedRoom | None:
    """Fit ``spec`` inside ``cell`` respecting area, dimension, and aspect-ratio bounds.

    ``mode``:
    - ``"fill"``: expand as close as possible to the cell bounds (maximizes wall sharing).
    - ``"target"``: shrink toward ``target_m2`` / minimum feasible size (creates residual
      gaps for separation constraints or oversized single-room boundaries).
    """
    cell_w, cell_h = rect_dimensions(cell)
    if cell_w * cell_h < spec.area.min_m2 - tol:
        return None

    for rot in (0, 90):
        w_range = spec.width if rot == 0 else spec.length
        h_range = spec.length if rot == 0 else spec.width

        min_w = w_range.min_m
        max_w = cell_w if w_range.max_m is None else min(cell_w, w_range.max_m)
        min_h = h_range.min_m
        max_h = cell_h if h_range.max_m is None else min(cell_h, h_range.max_m)

        if max_w < min_w - tol or max_h < min_h - tol:
            continue

        # Clamp slight EPS slack cleanly to avoid inverted bounds.
        max_w = max(max_w, min_w)
        max_h = max(max_h, min_h)
        if max_w > cell_w + tol or max_h > cell_h + tol:
            continue
        max_w = min(max_w, cell_w)
        max_h = min(max_h, cell_h)

        if mode == "fill":
            w, h = max_w, max_h
        else:
            desired_area = _spec_target_area(spec)
            if spec.area.max_m2 is not None:
                desired_area = min(desired_area, spec.area.max_m2)
            # Start near target area preserving the cell's proportion, then clamp.
            scale = math.sqrt(max(desired_area, spec.area.min_m2) / (max_w * max_h))
            scale = min(1.0, scale)
            w = max(min_w, min(max_w, max_w * scale))
            h = max(min_h, min(max_h, max_h * scale))

        # Enforce max_area_m2 by shrinking the longer side first.
        if spec.area.max_m2 is not None and w * h > spec.area.max_m2 + tol:
            if w >= h:
                cand_w = max(min_w, spec.area.max_m2 / h)
                w = cand_w
                if w * h > spec.area.max_m2 + tol:
                    h = max(min_h, spec.area.max_m2 / w)
            else:
                cand_h = max(min_h, spec.area.max_m2 / w)
                h = cand_h
                if w * h > spec.area.max_m2 + tol:
                    w = max(min_w, spec.area.max_m2 / h)

        # Enforce max_aspect_ratio by shrinking the longer side.
        if spec.max_aspect_ratio is not None:
            ratio = max(w, h) / min(w, h)
            if ratio > spec.max_aspect_ratio + tol:
                if w > h:
                    w = max(min_w, min(w, h * spec.max_aspect_ratio))
                else:
                    h = max(min_h, min(h, w * spec.max_aspect_ratio))

        # Final validity check against all hard per-room specs.
        area = w * h
        if area < spec.area.min_m2 - tol:
            continue
        if spec.area.max_m2 is not None and area > spec.area.max_m2 + tol:
            continue
        if w < min_w - tol or h < min_h - tol:
            continue
        if w_range.max_m is not None and w > w_range.max_m + tol:
            continue
        if h_range.max_m is not None and h > h_range.max_m + tol:
            continue
        if spec.max_aspect_ratio is not None and (max(w, h) / min(w, h)) > spec.max_aspect_ratio + tol:
            continue

        bounds = _anchor_within_cell(cell, w, h, spec.preferred_direction, corner_bias)
        rot_typed: RotationDeg = rot  # type: ignore[assignment]
        return PlacedRoom(
            spec_id=spec.id,
            room_type=spec.room_type,
            name=spec.name,
            subtype=spec.subtype,
            floor_level=floor_level,
            floor_id=floor_id,
            bounds=bounds,
            rotation_deg=rot_typed,
            properties=dict(spec.properties),
        )
    return None


# --- 3. Deterministic guillotine candidate generation ---


def _canonical_orderings(
    specs: Sequence[RoomSpec],
    constraint_set: LayoutConstraintSet,
) -> list[tuple[RoomSpec, ...]]:
    """Build a small, deterministic set of room orderings for backtracking."""
    base = tuple(sorted(specs, key=lambda s: (-_spec_target_area(s), s.id)))
    orderings: list[tuple[RoomSpec, ...]] = [base]

    # Ordering grouped around hard-adjacent pairs so connected rooms split together.
    hard_adj_map: dict[str, set[str]] = {s.id: set() for s in specs}
    for adj in constraint_set.adjacencies:
        if adj.priority == ConstraintPriority.HARD:
            if adj.room_a_id in hard_adj_map and adj.room_b_id in hard_adj_map:
                hard_adj_map[adj.room_a_id].add(adj.room_b_id)
                hard_adj_map[adj.room_b_id].add(adj.room_a_id)

    if any(hard_adj_map.values()):
        grouped: list[RoomSpec] = []
        spec_by_id = {s.id: s for s in base}
        visited: set[str] = set()
        for s in base:
            if s.id in visited:
                continue
            stack = [s.id]
            while stack:
                curr = stack.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                grouped.append(spec_by_id[curr])
                for nbr in sorted(hard_adj_map[curr]):
                    if nbr not in visited:
                        stack.append(nbr)
        grouped_tuple = tuple(grouped)
        if grouped_tuple not in orderings:
            orderings.append(grouped_tuple)

    # Also include ID-sorted ordering for small problems where area-first misses tight fits.
    by_id = tuple(sorted(specs, key=lambda s: s.id))
    if by_id not in orderings:
        orderings.append(by_id)

    return orderings


def _safe_split(
    region: Rect,
    axis: str,
    cut: float,
    grid_m: float | None,
) -> tuple[Rect, Rect] | None:
    try:
        if axis == "v":
            return split_rect_vertical(region, cut, grid_m=grid_m)
        return split_rect_horizontal(region, cut, grid_m=grid_m)
    except ValueError:
        return None


def _candidate_cut_positions(
    region: Rect,
    axis: str,
    left_group: Sequence[RoomSpec],
    right_group: Sequence[RoomSpec],
    grid_m: float | None,
    tol: float,
) -> list[float]:
    """Generate deterministic candidate cut positions for a bipartition."""
    r_min, r_max = (
        (region.min_x, region.max_x) if axis == "v" else (region.min_y, region.max_y)
    )
    span = r_max - r_min
    cross = (region.max_y - region.min_y) if axis == "v" else (region.max_x - region.min_x)
    if span <= tol or cross <= tol:
        return []

    left_target = math.fsum(_spec_target_area(s) for s in left_group)
    right_target = math.fsum(_spec_target_area(s) for s in right_group)
    total_target = left_target + right_target
    prop_frac = left_target / total_target if total_target > tol else 0.5

    left_min_area = math.fsum(_spec_min_effective_area(s) for s in left_group)
    right_min_area = math.fsum(_spec_min_effective_area(s) for s in right_group)
    min_left = max(left_min_area / cross, max(_spec_min_side(s) for s in left_group))
    min_right = max(right_min_area / cross, max(_spec_min_side(s) for s in right_group))

    if min_left + min_right > span + tol:
        return []

    lo = r_min + min_left
    hi = r_max - min_right
    if hi < lo - tol:
        return []
    lo = min(lo, hi)

    raw_cuts: list[float] = [
        min(max(r_min + span * prop_frac, lo), hi),
    ]
    # Add exact minimum-left and minimum-right cuts when room sizes differ markedly.
    if abs(hi - lo) > tol:
        raw_cuts.append(r_min + span * 0.5 if lo <= r_min + span * 0.5 <= hi else (lo + hi) * 0.5)
        raw_cuts.append(lo)
        raw_cuts.append(hi)

    # Deduplicate cuts within eps (or grid step).
    dedup: list[float] = []
    min_sep = grid_m * 0.5 if grid_m is not None else tol
    for cut in raw_cuts:
        if r_min + tol < cut < r_max - tol:
            if all(abs(cut - existing) > min_sep for existing in dedup):
                dedup.append(cut)
    return dedup


def _iter_cell_partitions(
    region: Rect,
    group: Sequence[RoomSpec],
    *,
    grid_m: float | None,
    tol: float,
    budget: list[int],
):
    """Yield deterministic ``dict[spec_id, Rect]`` partitions of ``region`` for ``group``."""
    if budget[0] <= 0:
        return
    n = len(group)
    rw, rh = rect_dimensions(region)
    r_area = rw * rh
    min_area = math.fsum(_spec_min_effective_area(s) for s in group)
    if min_area > r_area + tol:
        return

    if n == 1:
        spec = group[0]
        if _room_fits_rect_dims(spec, rw, rh, tol):
            yield {spec.id: region}
        return

    # Prefer cutting perpendicular to the longer dimension first (favors square rooms).
    axes = ("v", "h") if rw >= rh else ("h", "v")
    split_indices = range(1, n)

    for axis in axes:
        for idx in split_indices:
            left_group = group[:idx]
            right_group = group[idx:]
            cuts = _candidate_cut_positions(region, axis, left_group, right_group, grid_m, tol)
            for cut in cuts:
                split_res = _safe_split(region, axis, cut, grid_m)
                if split_res is None:
                    continue
                rect_a, rect_b = split_res
                for left_map in _iter_cell_partitions(
                    rect_a, left_group, grid_m=grid_m, tol=tol, budget=budget
                ):
                    for right_map in _iter_cell_partitions(
                        rect_b, right_group, grid_m=grid_m, tol=tol, budget=budget
                    ):
                        if budget[0] <= 0:
                            return
                        yield {**left_map, **right_map}
                # Try swapping halves on the same cut for direction/separation flexibility.
                if n <= 4 and budget[0] > 0:
                    for left_map in _iter_cell_partitions(
                        rect_b, left_group, grid_m=grid_m, tol=tol, budget=budget
                    ):
                        for right_map in _iter_cell_partitions(
                            rect_a, right_group, grid_m=grid_m, tol=tol, budget=budget
                        ):
                            if budget[0] <= 0:
                                return
                            yield {**left_map, **right_map}


# --- 4. Candidate materialization & scoring ---


def _build_floor_layout_from_cells(
    cells: dict[str, Rect],
    specs: Sequence[RoomSpec],
    boundary: Rect,
    *,
    floor_level: int,
    floor_id: str | None,
    mode: str,
    use_opposite_corners: bool,
    tol: float,
) -> FloorLayout | None:
    """Materialize a ``FloorLayout`` by fitting each ``RoomSpec`` inside its cell."""
    cx_b = (boundary.min_x + boundary.max_x) * 0.5
    cy_b = (boundary.min_y + boundary.max_y) * 0.5
    placed: list[PlacedRoom] = []
    for spec in sorted(specs, key=lambda s: s.id):
        cell = cells[spec.id]
        if use_opposite_corners:
            cell_cx = (cell.min_x + cell.max_x) * 0.5
            cell_cy = (cell.min_y + cell.max_y) * 0.5
            x_bias = "min" if cell_cx <= cx_b else "max"
            y_bias = "min" if cell_cy <= cy_b else "max"
            corner_bias = (x_bias, y_bias)
        else:
            corner_bias = ("min", "min")

        room = _fit_room_in_cell(
            spec,
            cell,
            floor_level=floor_level,
            floor_id=floor_id,
            mode=mode,
            corner_bias=corner_bias,
            tol=tol,
        )
        if room is None:
            return None
        placed.append(room)

    return FloorLayout(
        floor_id=floor_id,
        level=floor_level,
        boundary=boundary,
        rooms=placed,
    )


def _score_candidate(
    floor_layout: FloorLayout,
    evaluation: LayoutEvaluation,
    specs: Sequence[RoomSpec],
) -> tuple[float, float, float, tuple[tuple[str, float, float, float, float], ...]]:
    """Deterministic ranking key (lower is better)."""
    spec_map = {s.id: s for s in specs}
    area_err = math.fsum(
        abs(room.area_m2 - _spec_target_area(spec_map[room.spec_id]))
        for room in floor_layout.rooms
    )
    residual = max(0.0, floor_layout.boundary_area_m2 - floor_layout.total_room_area_m2)
    sig = tuple(
        (r.spec_id, r.bounds.min_x, r.bounds.min_y, r.bounds.max_x, r.bounds.max_y)
        for r in floor_layout.rooms
    )
    return (evaluation.total_penalty, area_err, residual, sig)


def _failure_result(
    reasons: Sequence[PlacementFailureReason],
    messages: Sequence[str],
    *,
    evaluation: LayoutEvaluation | None = None,
    candidates_evaluated: int = 0,
    search_truncated: bool = False,
) -> PlacementResult:
    dedup_reasons = tuple(dict.fromkeys(reasons))
    dedup_msgs = tuple(dict.fromkeys(messages))
    return PlacementResult(
        success=False,
        floor_layout=None,
        evaluation=evaluation,
        failure_reasons=dedup_reasons,
        messages=dedup_msgs,
        score=None,
        residual_area_m2=0.0,
        candidates_evaluated=candidates_evaluated,
        search_truncated=search_truncated,
    )


# --- 5. Public entry point ---


def place_single_floor_rooms(
    boundary: Rect,
    room_specs: Sequence[RoomSpec],
    constraint_set: LayoutConstraintSet,
    *,
    floor_level: int = 0,
    floor_id: str | None = None,
    grid_m: float | None = DEFAULT_GRID_M,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    eps: float = DEFAULT_EPS,
) -> PlacementResult:
    """Deterministically place axis-aligned rooms inside ``boundary`` on one floor.

    Uses constraint-guided guillotine binary subdivision with deterministic
    backtracking. Validates every candidate with ``evaluate_floor_layout()`` and
    never silently relaxes hard constraints.

    Raises ``ValueError`` for invalid caller inputs; returns
    ``PlacementResult(success=False, ...)`` for geometric or constraint
    infeasibility.
    """
    tol, snap_step, limit, level = _validate_inputs(
        boundary,
        room_specs,
        constraint_set,
        floor_level=floor_level,
        floor_id=floor_id,
        grid_m=grid_m,
        max_candidates=max_candidates,
        eps=eps,
    )

    pre_reasons, pre_messages = _preflight_checks(
        boundary, room_specs, constraint_set, level, tol
    )
    if pre_reasons:
        return _failure_result(pre_reasons, pre_messages)

    has_separation = any(
        sep.priority == ConstraintPriority.HARD for sep in constraint_set.separations
    )
    fit_modes: tuple[tuple[str, bool], ...] = (
        (("fill", False), ("target", True), ("target", False))
        if has_separation
        else (("fill", False), ("target", False))
    )

    orderings = _canonical_orderings(room_specs, constraint_set)
    evaluated = 0
    budget = [limit]

    best_feasible: tuple[Any, FloorLayout, LayoutEvaluation] | None = None
    best_infeasible: tuple[int, float, FloorLayout, LayoutEvaluation] | None = None

    for ordering in orderings:
        if evaluated >= limit:
            break
        for cells in _iter_cell_partitions(
            boundary, ordering, grid_m=snap_step, tol=tol, budget=budget
        ):
            if evaluated >= limit:
                break
            for mode, opp_corners in fit_modes:
                if evaluated >= limit:
                    break
                candidate = _build_floor_layout_from_cells(
                    cells,
                    room_specs,
                    boundary,
                    floor_level=level,
                    floor_id=floor_id,
                    mode=mode,
                    use_opposite_corners=opp_corners,
                    tol=tol,
                )
                if candidate is None:
                    continue
                ev = evaluate_floor_layout(candidate, constraint_set, eps=tol)
                evaluated += 1
                budget[0] = limit - evaluated

                if ev.is_feasible:
                    key = _score_candidate(candidate, ev, room_specs)
                    if best_feasible is None or key < best_feasible[0]:
                        best_feasible = (key, candidate, ev)
                else:
                    inf_key = (len(ev.hard_violations), ev.total_penalty)
                    if best_infeasible is None or inf_key < (
                        best_infeasible[0],
                        best_infeasible[1],
                    ):
                        best_infeasible = (inf_key[0], inf_key[1], candidate, ev)

    if best_feasible is not None:
        _, chosen_layout, chosen_ev = best_feasible
        residual = max(0.0, chosen_layout.boundary_area_m2 - chosen_layout.total_room_area_m2)
        return PlacementResult(
            success=True,
            floor_layout=chosen_layout,
            evaluation=chosen_ev,
            failure_reasons=(),
            messages=(),
            score=chosen_ev.total_penalty,
            residual_area_m2=residual,
            candidates_evaluated=evaluated,
            search_truncated=evaluated >= limit,
        )

    truncated = evaluated >= limit
    reasons: list[PlacementFailureReason] = [PlacementFailureReason.HARD_CONSTRAINT_VIOLATION]
    messages: list[str] = []
    diag_eval: LayoutEvaluation | None = None

    if best_infeasible is not None:
        diag_eval = best_infeasible[3]
        for hv in diag_eval.hard_violations:
            messages.append(hv.message)
            if hv.kind == ConstraintKind.FLOOR_ASSIGNMENT:
                reasons.append(PlacementFailureReason.FLOOR_RESTRICTION_VIOLATION)
    else:
        messages.append(
            "No rectangular subdivision could fit all rooms within their dimension and area bounds."
        )

    if truncated:
        reasons.append(PlacementFailureReason.SEARCH_LIMIT_EXCEEDED)
        messages.append(
            f"Search stopped after evaluating max_candidates={limit} without a feasible layout."
        )

    return _failure_result(
        reasons,
        messages,
        evaluation=diag_eval,
        candidates_evaluated=evaluated,
        search_truncated=truncated,
    )
