"""Deterministic atomic wall extraction from rectangular rooms and floor footprints.

Conventions:
- Coordinates are in metres (origin bottom-left, x east, y north).
- Wall centerlines lie flush on room boundaries (no thickness offset applied).
- Horizontal segments run left -> right (``start.x < end.x``).
- Vertical segments run bottom -> top (``start.y < end.y``).
- No raw floating-point coordinates are used as dictionary keys; collinear
  lines and breakpoints are clustered using ``eps`` tolerance with explicit
  chaining-drift rejection and ``math.fsum()`` canonical means.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import Polygon, box

from planova.layout.geometry import polygon_to_rect
from planova.schema.building import Room, Wall
from planova.schema.common import Point2D, Rect, WallKind
from planova.validation.geometry import (
    DEFAULT_EPS,
    is_axis_aligned_segment,
    polygon_covers,
    polygon_to_shapely,
    polygons_overlap,
)

DEFAULT_EXT_WALL_THICKNESS_M: float = 0.23
DEFAULT_INT_WALL_THICKNESS_M: float = 0.115

Orientation = Literal["h", "v"]


class WallTopologyError(ValueError):
    """Structured error raised when room/footprint topology cannot produce valid walls."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        room_ids: tuple[str, ...] = (),
        segment: tuple[Point2D, Point2D] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.room_ids = room_ids
        self.segment = segment


@dataclass(frozen=True, slots=True)
class _RawEdge:
    """Axis-aligned edge extracted from a room or footprint boundary ring."""

    orientation: Orientation
    const_coord: float
    min_coord: float
    max_coord: float
    room_id: str | None  # None indicates a footprint boundary edge.


@dataclass(frozen=True, slots=True)
class _ClassifiedSegment:
    """Atomic wall segment prior to sorting and ID assignment."""

    orientation: Orientation
    start: Point2D
    end: Point2D
    kind: WallKind
    thickness_m: float
    room_ids: tuple[str, ...]


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_positive_finite(value: float, name: str) -> float:
    num = _require_finite(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {value!r}.")
    return num


def _validate_options(
    ext_thickness_m: float,
    int_thickness_m: float,
    id_prefix: str,
    start_index: int,
    eps: float,
) -> tuple[float, float, float]:
    ext_t = _require_positive_finite(ext_thickness_m, "ext_thickness_m")
    int_t = _require_positive_finite(int_thickness_m, "int_thickness_m")
    tol = _require_positive_finite(eps, "eps")
    if not isinstance(id_prefix, str) or not id_prefix.strip():
        raise ValueError(f"id_prefix must be a non-empty string, got {id_prefix!r}.")
    if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
        raise ValueError(f"start_index must be a non-negative int, got {start_index!r}.")
    return ext_t, int_t, tol


def normalize_segment(
    start: Point2D,
    end: Point2D,
    eps: float = DEFAULT_EPS,
) -> tuple[Point2D, Point2D]:
    """Return a canonically oriented copy of an axis-aligned segment.

    Horizontal segments run left -> right; vertical segments run bottom -> top.
    Rejects non-finite coordinates, zero/near-zero lengths, and diagonals.
    """
    tol = _require_positive_finite(eps, "eps")
    sx = _require_finite(start.x, "start.x")
    sy = _require_finite(start.y, "start.y")
    ex = _require_finite(end.x, "end.x")
    ey = _require_finite(end.y, "end.y")
    p_start = Point2D(x=sx, y=sy)
    p_end = Point2D(x=ex, y=ey)

    dx = abs(ex - sx)
    dy = abs(ey - sy)
    if dx <= tol and dy <= tol:
        raise ValueError("Segment must have length greater than eps.")
    if not is_axis_aligned_segment(p_start, p_end, eps=tol):
        raise ValueError("Segment must be axis-aligned.")

    if dy <= tol:
        return (p_start, p_end) if sx <= ex else (p_end, p_start)
    return (p_start, p_end) if sy <= ey else (p_end, p_start)


def _edge_from_points(
    start: Point2D,
    end: Point2D,
    room_id: str | None,
    eps: float,
) -> _RawEdge:
    p1, p2 = normalize_segment(start, end, eps=eps)
    if abs(p1.y - p2.y) <= eps:
        const_y = math.fsum(sorted((p1.y, p2.y))) * 0.5
        return _RawEdge("h", const_y, p1.x, p2.x, room_id)
    const_x = math.fsum(sorted((p1.x, p2.x))) * 0.5
    return _RawEdge("v", const_x, p1.y, p2.y, room_id)


def _validate_ring_edges(
    coords: Sequence[tuple[float, ...]],
    ring_label: str,
    eps: float,
) -> list[_RawEdge]:
    if len(coords) < 4:
        raise WallTopologyError(
            "invalid_footprint",
            f"Footprint {ring_label} must contain at least 4 coordinates.",
        )
    points: list[Point2D] = []
    for idx, coord in enumerate(coords):
        if len(coord) < 2:
            raise WallTopologyError(
                "invalid_footprint",
                f"Footprint {ring_label}[{idx}] must have at least 2 coordinates.",
            )
        x, y = coord[0], coord[1]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise WallTopologyError(
                "invalid_footprint",
                f"Footprint {ring_label}[{idx}] has non-finite coordinates ({x!r}, {y!r}).",
            )
        points.append(Point2D(x=float(x), y=float(y)))

    if abs(points[0].x - points[-1].x) > eps or abs(points[0].y - points[-1].y) > eps:
        raise WallTopologyError(
            "invalid_footprint",
            f"Footprint {ring_label} must be closed.",
        )

    edges: list[_RawEdge] = []
    for idx in range(len(points) - 1):
        try:
            edges.append(_edge_from_points(points[idx], points[idx + 1], None, eps))
        except ValueError as exc:
            raise WallTopologyError(
                "invalid_footprint",
                f"Footprint {ring_label} segment {idx} is invalid: {exc}",
            ) from exc
    return edges


def _validate_and_extract_footprint(
    footprint: Rect | Polygon,
    eps: float,
) -> tuple[Polygon, list[_RawEdge]]:
    if isinstance(footprint, Rect):
        try:
            min_x = _require_finite(footprint.min_x, "footprint.min_x")
            min_y = _require_finite(footprint.min_y, "footprint.min_y")
            max_x = _require_finite(footprint.max_x, "footprint.max_x")
            max_y = _require_finite(footprint.max_y, "footprint.max_y")
        except ValueError as exc:
            raise WallTopologyError("invalid_footprint", str(exc)) from exc
        if max_x <= min_x + eps or max_y <= min_y + eps:
            raise WallTopologyError(
                "invalid_footprint",
                "Footprint Rect must have positive width and length greater than eps.",
            )
        poly = box(min_x, min_y, max_x, max_y)
        return poly, _validate_ring_edges(list(poly.exterior.coords), "exterior ring", eps)

    if not isinstance(footprint, Polygon):
        raise WallTopologyError(
            "invalid_footprint",
            f"Footprint must be a Rect or Shapely Polygon, got {type(footprint).__name__}.",
        )
    if footprint.is_empty:
        raise WallTopologyError("invalid_footprint", "Footprint Polygon is empty.")

    # Check finite coords before Shapely validity checks.
    edges = _validate_ring_edges(list(footprint.exterior.coords), "exterior ring", eps)
    for ring_idx, interior in enumerate(footprint.interiors):
        edges.extend(
            _validate_ring_edges(list(interior.coords), f"interior ring {ring_idx}", eps)
        )

    if not footprint.is_valid:
        raise WallTopologyError("invalid_footprint", "Footprint Polygon is geometrically invalid.")
    if footprint.area <= eps:
        raise WallTopologyError(
            "invalid_footprint",
            "Footprint Polygon must have area greater than eps.",
        )
    return footprint, edges


def _validate_rooms(
    rooms: Sequence[Room],
    footprint_poly: Polygon,
    eps: float,
) -> tuple[list[tuple[str, Rect, Polygon]], list[_RawEdge]]:
    seen_ids: set[str] = set()
    validated: list[tuple[str, Rect, Polygon]] = []
    edges: list[_RawEdge] = []

    for room in rooms:
        if room.id in seen_ids:
            raise WallTopologyError(
                "duplicate_room_id",
                f"Duplicate room ID {room.id!r}.",
                room_ids=(room.id,),
            )
        seen_ids.add(room.id)

        try:
            rect = polygon_to_rect(room.polygon)
        except ValueError as exc:
            raise WallTopologyError(
                "invalid_room_polygon",
                f"Room {room.id!r} has an invalid polygon: {exc}",
                room_ids=(room.id,),
            ) from exc

        room_poly = polygon_to_shapely(room.polygon)
        if not polygon_covers(footprint_poly, room_poly, eps=eps):
            raise WallTopologyError(
                "room_outside_footprint",
                f"Room {room.id!r} lies outside the building floor footprint.",
                room_ids=(room.id,),
            )
        validated.append((room.id, rect, room_poly))
        bl = Point2D(x=rect.min_x, y=rect.min_y)
        br = Point2D(x=rect.max_x, y=rect.min_y)
        tr = Point2D(x=rect.max_x, y=rect.max_y)
        tl = Point2D(x=rect.min_x, y=rect.max_y)
        edges.extend(
            (
                _edge_from_points(bl, br, room.id, eps),
                _edge_from_points(tl, tr, room.id, eps),
                _edge_from_points(bl, tl, room.id, eps),
                _edge_from_points(br, tr, room.id, eps),
            )
        )

    for i in range(len(validated)):
        id_a, _, poly_a = validated[i]
        for j in range(i + 1, len(validated)):
            id_b, _, poly_b = validated[j]
            if polygons_overlap(poly_a, poly_b, eps=eps):
                raise WallTopologyError(
                    "overlapping_rooms",
                    f"Rooms {id_a!r} and {id_b!r} have overlapping interiors.",
                    room_ids=tuple(sorted((id_a, id_b))),
                )

    return validated, edges


def _cluster_values(values: Iterable[float], eps: float, label: str) -> list[list[float]]:
    """Cluster sorted floats within ``eps`` and reject chaining drift wider than ``eps``."""
    ordered = sorted(values)
    if not ordered:
        return []
    clusters: list[list[float]] = [[ordered[0]]]
    for val in ordered[1:]:
        if val - clusters[-1][-1] <= eps:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    for cluster in clusters:
        if cluster[-1] - cluster[0] > eps:
            raise WallTopologyError(
                "tolerance_ambiguity",
                f"{label} cluster span ({cluster[-1] - cluster[0]:.3e}) exceeds eps ({eps:.3e}).",
            )
    return clusters


def _canonical_mean(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return math.fsum(ordered) / len(ordered)


def _cluster_edges_by_line(
    edges: Sequence[_RawEdge],
    eps: float,
) -> list[tuple[float, list[_RawEdge]]]:
    if not edges:
        return []
    ordered = sorted(edges, key=lambda e: (e.const_coord, e.min_coord, e.max_coord))
    groups: list[list[_RawEdge]] = [[ordered[0]]]
    for edge in ordered[1:]:
        if edge.const_coord - groups[-1][-1].const_coord <= eps:
            groups[-1].append(edge)
        else:
            groups.append([edge])

    result: list[tuple[float, list[_RawEdge]]] = []
    for group in groups:
        span = group[-1].const_coord - group[0].const_coord
        if span > eps:
            raise WallTopologyError(
                "tolerance_ambiguity",
                f"Collinear line cluster span ({span:.3e}) exceeds eps ({eps:.3e}).",
            )
        line_coord = _canonical_mean([edge.const_coord for edge in group])
        result.append((line_coord, group))
    return result


def _classify_segment(
    orientation: Orientation,
    start: Point2D,
    end: Point2D,
    covering_room_ids: tuple[str, ...],
    on_footprint: bool,
    ext_thickness_m: float,
    int_thickness_m: float,
) -> _ClassifiedSegment | None:
    count = len(covering_room_ids)
    if count == 0:
        return None
    if count == 1:
        if not on_footprint:
            raise WallTopologyError(
                "ambiguous_single_room_segment",
                (
                    f"Single-room segment ({start.x}, {start.y}) -> ({end.x}, {end.y}) for "
                    f"room {covering_room_ids[0]!r} does not lie on the building footprint."
                ),
                room_ids=covering_room_ids,
                segment=(start, end),
            )
        return _ClassifiedSegment(
            orientation=orientation,
            start=start,
            end=end,
            kind=WallKind.EXTERIOR,
            thickness_m=ext_thickness_m,
            room_ids=covering_room_ids,
        )
    if count == 2:
        if on_footprint:
            raise WallTopologyError(
                "invalid_topology",
                (
                    f"Segment ({start.x}, {start.y}) -> ({end.x}, {end.y}) shared by "
                    f"{list(covering_room_ids)} also lies on the building footprint."
                ),
                room_ids=covering_room_ids,
                segment=(start, end),
            )
        return _ClassifiedSegment(
            orientation=orientation,
            start=start,
            end=end,
            kind=WallKind.INTERIOR,
            thickness_m=int_thickness_m,
            room_ids=covering_room_ids,
        )
    raise WallTopologyError(
        "too_many_rooms_on_segment",
        (
            f"Segment ({start.x}, {start.y}) -> ({end.x}, {end.y}) is shared by "
            f"{count} rooms: {list(covering_room_ids)}."
        ),
        room_ids=covering_room_ids,
        segment=(start, end),
    )


def _split_line_cluster(
    orientation: Orientation,
    line_coord: float,
    group: Sequence[_RawEdge],
    ext_thickness_m: float,
    int_thickness_m: float,
    eps: float,
) -> list[_ClassifiedSegment]:
    bp_values: list[float] = []
    for edge in group:
        bp_values.append(edge.min_coord)
        bp_values.append(edge.max_coord)
    bp_clusters = _cluster_values(bp_values, eps, "Breakpoint")
    breakpoints = [_canonical_mean(cluster) for cluster in bp_clusters]

    classified: list[_ClassifiedSegment] = []
    for i in range(len(breakpoints) - 1):
        seg_min = breakpoints[i]
        seg_max = breakpoints[i + 1]
        if seg_max - seg_min <= eps:
            continue
        room_id_set: set[str] = set()
        on_footprint = False
        for edge in group:
            if edge.min_coord <= seg_min + eps and edge.max_coord >= seg_max - eps:
                if edge.room_id is None:
                    on_footprint = True
                else:
                    room_id_set.add(edge.room_id)
        if not room_id_set:
            continue
        start = (
            Point2D(x=seg_min, y=line_coord)
            if orientation == "h"
            else Point2D(x=line_coord, y=seg_min)
        )
        end = (
            Point2D(x=seg_max, y=line_coord)
            if orientation == "h"
            else Point2D(x=line_coord, y=seg_max)
        )
        seg = _classify_segment(
            orientation,
            start,
            end,
            tuple(sorted(room_id_set)),
            on_footprint,
            ext_thickness_m,
            int_thickness_m,
        )
        if seg is not None:
            classified.append(seg)
    return classified


def extract_atomic_walls(
    rooms: Sequence[Room],
    footprint: Rect | Polygon,
    *,
    ext_thickness_m: float = DEFAULT_EXT_WALL_THICKNESS_M,
    int_thickness_m: float = DEFAULT_INT_WALL_THICKNESS_M,
    id_prefix: str = "wall",
    start_index: int = 1,
    reserved_ids: AbstractSet[str] = frozenset(),
    eps: float = DEFAULT_EPS,
) -> tuple[list[Wall], dict[str, list[str]]]:
    """Extract deduplicated, T-junction-split atomic walls and room-to-wall mapping.

    The ``footprint`` parameter must be the **actual building footprint** for
    the floor (``Rect`` or Shapely ``Polygon``, optionally containing interior
    courtyard holes). Input ``Room`` instances are never mutated.
    """
    ext_t, int_t, tol = _validate_options(
        ext_thickness_m, int_thickness_m, id_prefix, start_index, eps
    )
    footprint_poly, footprint_edges = _validate_and_extract_footprint(footprint, tol)
    if not rooms:
        return ([], {})

    validated_rooms, room_edges = _validate_rooms(rooms, footprint_poly, tol)
    all_edges = [*room_edges, *footprint_edges]

    horiz_edges = [edge for edge in all_edges if edge.orientation == "h"]
    vert_edges = [edge for edge in all_edges if edge.orientation == "v"]

    classified: list[_ClassifiedSegment] = []
    for orientation, edge_subset in (("h", horiz_edges), ("v", vert_edges)):
        for line_coord, group in _cluster_edges_by_line(edge_subset, tol):
            classified.extend(
                _split_line_cluster(orientation, line_coord, group, ext_t, int_t, tol)
            )

    horiz_segs = sorted(
        (s for s in classified if s.orientation == "h"),
        key=lambda s: (s.start.y, s.start.x, s.end.x),
    )
    vert_segs = sorted(
        (s for s in classified if s.orientation == "v"),
        key=lambda s: (s.start.x, s.start.y, s.end.y),
    )
    ordered_segs = [*horiz_segs, *vert_segs]

    walls: list[Wall] = []
    room_wall_ids: dict[str, list[str]] = {room_id: [] for room_id, _, _ in sorted(validated_rooms)}

    for offset, seg in enumerate(ordered_segs):
        wall_id = f"{id_prefix}_{start_index + offset:03d}"
        if wall_id in reserved_ids:
            raise WallTopologyError(
                "wall_id_collision",
                f"Generated wall ID {wall_id!r} collides with reserved_ids.",
                room_ids=seg.room_ids,
                segment=(seg.start, seg.end),
            )
        walls.append(
            Wall(
                id=wall_id,
                start=seg.start,
                end=seg.end,
                thickness_m=seg.thickness_m,
                kind=seg.kind,
                room_ids=list(seg.room_ids),
                opening_ids=[],
            )
        )
        for room_id in seg.room_ids:
            room_wall_ids[room_id].append(wall_id)

    for wall_ids in room_wall_ids.values():
        wall_ids.sort()

    return walls, room_wall_ids
