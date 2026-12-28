"""Deterministic analytical staircase positioning between two Planova floors.

Conventions:
- Coordinates and dimensions are in metres (origin bottom-left, x east, y north).
- ``position`` is the bottom-left ``(min_x, min_y)`` corner of the axis-aligned
  staircase footprint, matching ``planova.validation.geometry.stair_footprint()``.
- ``0`` and ``180`` degrees place ``width_m`` along X and ``run_m`` along Y.
- ``90`` and ``270`` degrees place ``run_m`` along X and ``width_m`` along Y.
- ``DEFAULT_STAIR_MARGIN_M = 0.0`` permits boundary contact with staircase rooms.
- Automatic placement centers analytically inside the common overlap region of
  the two staircase rooms without grid snapping.

Schema limitations:
- ``StairShape.STRAIGHT`` uses its exact rectangular footprint.
- ``StairShape.L_SHAPED`` uses **only its rectangular bounding envelope**
  (``width_m`` x ``run_m``), because the current ``Stair`` schema has no leg,
  landing, or turn-direction fields. This is NOT true L-shaped geometry.
- U-shaped stairs are **not supported** by ``StairShape`` and are rejected with
  ``ValueError``.
- Rotation ``180`` and ``270`` do not produce distinct directional footprints in
  the existing validation helper; their metadata is preserved when supplied
  explicitly. No entry/exit direction semantics are invented here.
- Input ``Floor``, ``Room``, and ``Stair`` instances are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Set as AbstractSet

from planova.layout.geometry import polygon_to_rect
from planova.schema.building import Floor, Room, Stair
from planova.schema.common import Point2D, Rect, RoomType, RotationDeg, StairShape
from planova.validation.geometry import (
    DEFAULT_EPS,
    polygon_covers,
    polygon_to_shapely,
    stair_footprint,
)

DEFAULT_STAIR_MARGIN_M: float = 0.0

_VALID_ROTATIONS: tuple[RotationDeg, ...] = (0, 90, 180, 270)
_AUTO_ROTATIONS: tuple[RotationDeg, ...] = (0, 90)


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


def _require_greater_than_eps(value: float, name: str, eps: float) -> float:
    num = _require_finite(value, name)
    if num <= eps:
        raise ValueError(f"{name} must be greater than eps ({eps}), got {value!r}.")
    return num


def _validate_rotation(rotation_deg: object) -> RotationDeg:
    if isinstance(rotation_deg, bool) or not isinstance(rotation_deg, int):
        raise ValueError(
            f"rotation_deg must be one of {_VALID_ROTATIONS}, got {rotation_deg!r}."
        )
    if rotation_deg not in _VALID_ROTATIONS:
        raise ValueError(
            f"rotation_deg must be one of {_VALID_ROTATIONS}, got {rotation_deg!r}."
        )
    return rotation_deg  # type: ignore[return-value]


def _validate_shape(shape: object) -> StairShape:
    if isinstance(shape, str) and shape.strip().lower() == "u_shaped":
        raise ValueError(
            "Unsupported stair shape 'u_shaped': only 'straight' and 'l_shaped' "
            "(rectangular bounding envelope) are supported by the current schema."
        )
    if isinstance(shape, StairShape):
        return shape
    try:
        return StairShape(shape)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ValueError(
            f"Invalid stair shape {shape!r}: only 'straight' and 'l_shaped' "
            "(rectangular bounding envelope) are supported."
        ) from exc


def _footprint_extents(width_m: float, run_m: float, rotation_deg: RotationDeg) -> tuple[float, float]:
    """Return ``(size_x, size_y)`` matching ``validation.geometry.stair_footprint()``."""
    if rotation_deg in (0, 180):
        return width_m, run_m
    return run_m, width_m


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _collect_floor_entity_ids(floor: Floor) -> set[str]:
    """Collect all entity IDs already present on a floor."""
    ids: set[str] = {floor.id}
    for room in floor.rooms:
        ids.add(room.id)
        for item in room.furniture:
            ids.add(item.id)
        for light in room.lights:
            ids.add(light.id)
    for wall in floor.walls:
        ids.add(wall.id)
    for door in floor.doors:
        ids.add(door.id)
    for window in floor.windows:
        ids.add(window.id)
    for stair in floor.stairs:
        ids.add(stair.id)
    return ids


def _verify_room_membership(floor: Floor, room: Room, label: str) -> None:
    matches = [candidate for candidate in floor.rooms if candidate.id == room.id]
    if not matches:
        raise ValueError(f"{label} room {room.id!r} does not belong to floor {floor.id!r}.")
    if matches[0].type != room.type or matches[0].polygon != room.polygon:
        raise ValueError(
            f"{label} room {room.id!r} does not match the room stored on floor {floor.id!r}."
        )


def stair_footprint_rect(
    position: Point2D,
    width_m: float,
    run_m: float,
    rotation_deg: RotationDeg,
    *,
    eps: float = DEFAULT_EPS,
) -> Rect:
    """Validate inputs and return the axis-aligned footprint ``Rect`` matching ``stair_footprint()``.

    Follows the bottom-left corner anchor convention. Does not mutate inputs.
    """
    tol = _require_positive_finite(eps, "eps")
    px = _require_finite(position.x, "position.x")
    py = _require_finite(position.y, "position.y")
    width = _require_greater_than_eps(width_m, "width_m", tol)
    run = _require_greater_than_eps(run_m, "run_m", tol)
    rot = _validate_rotation(rotation_deg)

    fp = stair_footprint(Point2D(x=px, y=py), width, run, rot)
    min_x, min_y, max_x, max_y = fp.bounds
    return Rect(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)


def stair_anchor_bounds(
    from_room: Room,
    to_room: Room,
    width_m: float,
    run_m: float,
    rotation_deg: RotationDeg,
    *,
    margin_m: float = DEFAULT_STAIR_MARGIN_M,
    eps: float = DEFAULT_EPS,
) -> tuple[float, float, float, float] | None:
    """Return feasible bottom-left anchor bounds ``(min_x, min_y, max_x, max_y)``, or ``None``.

    Computes the common overlap rectangle of ``from_room`` and ``to_room``, applies
    ``margin_m`` on all four sides, and determines the valid bottom-left anchor range
    for the staircase bounding envelope. Supports exact tight fits where ``min == max``
    (including fits slightly smaller than ``width_m``/``run_m`` within ``eps``, clamped
    to a single midpoint anchor so bounds are never inverted).
    """
    tol = _require_positive_finite(eps, "eps")
    width = _require_greater_than_eps(width_m, "width_m", tol)
    run = _require_greater_than_eps(run_m, "run_m", tol)
    rot = _validate_rotation(rotation_deg)
    margin = _require_non_negative_finite(margin_m, "margin_m")

    from_rect = polygon_to_rect(from_room.polygon)
    to_rect = polygon_to_rect(to_room.polygon)

    common_min_x = max(from_rect.min_x, to_rect.min_x)
    common_min_y = max(from_rect.min_y, to_rect.min_y)
    common_max_x = min(from_rect.max_x, to_rect.max_x)
    common_max_y = min(from_rect.max_y, to_rect.max_y)

    if common_max_x <= common_min_x + tol or common_max_y <= common_min_y + tol:
        return None

    usable_min_x = common_min_x + margin
    usable_min_y = common_min_y + margin
    usable_max_x = common_max_x - margin
    usable_max_y = common_max_y - margin

    size_x, size_y = _footprint_extents(width, run, rot)

    min_anchor_x = usable_min_x
    max_anchor_x = usable_max_x - size_x
    min_anchor_y = usable_min_y
    max_anchor_y = usable_max_y - size_y

    if max_anchor_x < min_anchor_x - tol or max_anchor_y < min_anchor_y - tol:
        return None

    if max_anchor_x < min_anchor_x:
        mid_x = _normalize_zero((min_anchor_x + max_anchor_x) * 0.5)
        min_anchor_x = mid_x
        max_anchor_x = mid_x
    if max_anchor_y < min_anchor_y:
        mid_y = _normalize_zero((min_anchor_y + max_anchor_y) * 0.5)
        min_anchor_y = mid_y
        max_anchor_y = mid_y

    return (
        _normalize_zero(min_anchor_x),
        _normalize_zero(min_anchor_y),
        _normalize_zero(max_anchor_x),
        _normalize_zero(max_anchor_y),
    )


def validate_stair_placement(
    stair: Stair,
    from_floor: Floor,
    to_floor: Floor,
    *,
    strict_rise: bool = True,
    require_ascending: bool = True,
    eps: float = DEFAULT_EPS,
) -> list[str]:
    """Validate a ``Stair`` against its source and destination floors.

    Returns an empty list when valid, or a list of human-readable error strings.
    Does not mutate any input models.
    """
    tol = _require_positive_finite(eps, "eps")
    issues: list[str] = []

    if not isinstance(stair.id, str) or not stair.id.strip():
        issues.append(f"Stair ID must be non-empty, got {stair.id!r}.")
    if not isinstance(from_floor.id, str) or not from_floor.id.strip():
        issues.append(f"from_floor.id must be non-empty, got {from_floor.id!r}.")
    if not isinstance(to_floor.id, str) or not to_floor.id.strip():
        issues.append(f"to_floor.id must be non-empty, got {to_floor.id!r}.")
    if stair.from_floor_id != from_floor.id:
        issues.append(
            f"Stair {stair.id!r} from_floor_id {stair.from_floor_id!r} does not match "
            f"source floor {from_floor.id!r}."
        )
    if stair.to_floor_id != to_floor.id:
        issues.append(
            f"Stair {stair.id!r} to_floor_id {stair.to_floor_id!r} does not match "
            f"destination floor {to_floor.id!r}."
        )
    if from_floor.id == to_floor.id:
        issues.append(
            f"Stair {stair.id!r} must connect two distinct floors, got {from_floor.id!r}."
        )

    try:
        _validate_shape(stair.shape)
    except ValueError as exc:
        issues.append(str(exc))

    dims_valid = True
    for val, name in (
        (stair.width_m, "width_m"),
        (stair.run_m, "run_m"),
        (stair.rise_m, "rise_m"),
    ):
        try:
            _require_greater_than_eps(val, name, tol)
        except ValueError as exc:
            issues.append(str(exc))
            dims_valid = False

    pos_valid = True
    try:
        _require_finite(stair.position.x, "position.x")
        _require_finite(stair.position.y, "position.y")
    except ValueError as exc:
        issues.append(str(exc))
        pos_valid = False

    rot_valid = True
    try:
        _validate_rotation(stair.rotation_deg)
    except ValueError as exc:
        issues.append(str(exc))
        rot_valid = False

    try:
        from_elev = _require_finite(from_floor.elevation_m, "from_floor.elevation_m")
        to_elev = _require_finite(to_floor.elevation_m, "to_floor.elevation_m")
    except ValueError as exc:
        issues.append(str(exc))
    else:
        elev_diff = to_elev - from_elev
        if require_ascending and elev_diff <= tol:
            issues.append(
                f"Destination floor {to_floor.id!r} elevation ({to_elev} m) must be above "
                f"source floor {from_floor.id!r} elevation ({from_elev} m)."
            )
        expected_rise = elev_diff if require_ascending else abs(elev_diff)
        if strict_rise and dims_valid:
            if not (require_ascending and elev_diff <= tol):
                if abs(float(stair.rise_m) - expected_rise) > tol:
                    issues.append(
                        f"Stair {stair.id!r} rise_m ({stair.rise_m} m) does not match floor "
                        f"elevation difference ({expected_rise:.6f} m)."
                    )

    if len(stair.stair_room_ids) != 2:
        issues.append(
            f"Stair {stair.id!r} must reference exactly 2 stair_room_ids, "
            f"got {len(stair.stair_room_ids)}."
        )
        return issues

    from_room_id, to_room_id = stair.stair_room_ids
    if from_room_id == to_room_id:
        issues.append(
            f"Stair {stair.id!r} must reference two distinct staircase rooms, "
            f"got {from_room_id!r}."
        )

    from_room = next((r for r in from_floor.rooms if r.id == from_room_id), None)
    to_room = next((r for r in to_floor.rooms if r.id == to_room_id), None)
    if from_room is None:
        issues.append(
            f"Stair {stair.id!r} source room {from_room_id!r} not found on floor {from_floor.id!r}."
        )
    elif from_room.type != RoomType.STAIRCASE:
        issues.append(
            f"Stair {stair.id!r} source room {from_room_id!r} must have type 'staircase', "
            f"got {from_room.type!r}."
        )

    if to_room is None:
        issues.append(
            f"Stair {stair.id!r} destination room {to_room_id!r} not found on floor "
            f"{to_floor.id!r}."
        )
    elif to_room.type != RoomType.STAIRCASE:
        issues.append(
            f"Stair {stair.id!r} destination room {to_room_id!r} must have type 'staircase', "
            f"got {to_room.type!r}."
        )

    if from_room is not None and to_room is not None and dims_valid and pos_valid and rot_valid:
        fp = stair_footprint(
            stair.position,
            float(stair.width_m),
            float(stair.run_m),
            stair.rotation_deg,
        )
        try:
            polygon_to_rect(from_room.polygon)
        except ValueError as exc:
            issues.append(f"Source room {from_room.id!r} has an invalid polygon: {exc}")
        else:
            if not polygon_covers(polygon_to_shapely(from_room.polygon), fp, eps=tol):
                issues.append(
                    f"Stair {stair.id!r} footprint lies outside room {from_room.id!r} "
                    f"on floor {from_floor.id!r}."
                )

        try:
            polygon_to_rect(to_room.polygon)
        except ValueError as exc:
            issues.append(f"Destination room {to_room.id!r} has an invalid polygon: {exc}")
        else:
            if not polygon_covers(polygon_to_shapely(to_room.polygon), fp, eps=tol):
                issues.append(
                    f"Stair {stair.id!r} footprint lies outside room {to_room.id!r} "
                    f"on floor {to_floor.id!r}."
                )

    return issues


def place_stair_between_floors(
    from_floor: Floor,
    to_floor: Floor,
    from_room: Room,
    to_room: Room,
    *,
    stair_id: str,
    shape: StairShape = StairShape.STRAIGHT,
    width_m: float,
    run_m: float,
    position: Point2D | None = None,
    rotation_deg: RotationDeg | None = None,
    rise_m: float | None = None,
    margin_m: float = DEFAULT_STAIR_MARGIN_M,
    reserved_ids: AbstractSet[str] = frozenset(),
    require_ascending: bool = True,
    strict_rise: bool = True,
    eps: float = DEFAULT_EPS,
) -> Stair | None:
    """Analytically place a ``Stair`` between two staircase rooms on distinct floors.

    Note: ``StairShape.L_SHAPED`` is placed using its rectangular bounding envelope
    (``width_m`` x ``run_m``) matching ``validation.geometry.stair_footprint()``.
    U-shaped stairs are unsupported and raise ``ValueError``.

    Returns ``None`` if no geometrically feasible placement exists, or raises
    ``ValueError`` for invalid inputs or violated placement contracts.
    """
    tol = _require_positive_finite(eps, "eps")
    if not isinstance(stair_id, str) or not stair_id.strip():
        raise ValueError(f"stair_id must be a non-empty string, got {stair_id!r}.")
    if stair_id in reserved_ids:
        raise ValueError(f"stair_id {stair_id!r} collides with reserved_ids.")
    existing_ids = _collect_floor_entity_ids(from_floor) | _collect_floor_entity_ids(to_floor)
    if stair_id in existing_ids:
        raise ValueError(f"stair_id {stair_id!r} already exists on the supplied floors.")

    validated_shape = _validate_shape(shape)
    width = _require_greater_than_eps(width_m, "width_m", tol)
    run = _require_greater_than_eps(run_m, "run_m", tol)
    margin = _require_non_negative_finite(margin_m, "margin_m")

    explicit_rot = _validate_rotation(rotation_deg) if rotation_deg is not None else None
    explicit_pos: Point2D | None = None
    if position is not None:
        explicit_pos = Point2D(
            x=_require_finite(position.x, "position.x"),
            y=_require_finite(position.y, "position.y"),
        )

    if not isinstance(from_floor.id, str) or not from_floor.id.strip():
        raise ValueError(f"from_floor.id must be non-empty, got {from_floor.id!r}.")
    if not isinstance(to_floor.id, str) or not to_floor.id.strip():
        raise ValueError(f"to_floor.id must be non-empty, got {to_floor.id!r}.")
    if from_floor.id == to_floor.id:
        raise ValueError(f"Stair {stair_id!r} must connect two distinct floors.")
    if from_room.id == to_room.id:
        raise ValueError(f"Stair {stair_id!r} must reference two distinct staircase rooms.")

    _verify_room_membership(from_floor, from_room, "Source")
    _verify_room_membership(to_floor, to_room, "Destination")

    if from_room.type != RoomType.STAIRCASE:
        raise ValueError(
            f"Source room {from_room.id!r} must have type 'staircase', got {from_room.type!r}."
        )
    if to_room.type != RoomType.STAIRCASE:
        raise ValueError(
            f"Destination room {to_room.id!r} must have type 'staircase', got {to_room.type!r}."
        )

    polygon_to_rect(from_room.polygon)
    polygon_to_rect(to_room.polygon)

    from_elev = _require_finite(from_floor.elevation_m, "from_floor.elevation_m")
    to_elev = _require_finite(to_floor.elevation_m, "to_floor.elevation_m")
    elev_diff = to_elev - from_elev
    if require_ascending and elev_diff <= tol:
        raise ValueError(
            f"Destination floor {to_floor.id!r} elevation ({to_elev} m) must be above "
            f"source floor {from_floor.id!r} elevation ({from_elev} m)."
        )
    expected_rise = elev_diff if require_ascending else abs(elev_diff)
    if rise_m is None:
        if expected_rise <= tol:
            raise ValueError(
                f"Cannot derive positive stair rise from floors {from_floor.id!r} "
                f"({from_elev} m) and {to_floor.id!r} ({to_elev} m)."
            )
        chosen_rise = expected_rise
    else:
        chosen_rise = _require_greater_than_eps(rise_m, "rise_m", tol)
        if strict_rise and abs(chosen_rise - expected_rise) > tol:
            raise ValueError(
                f"Explicit rise_m ({chosen_rise} m) does not match floor elevation "
                f"difference ({expected_rise:.6f} m)."
            )

    from_poly = polygon_to_shapely(from_room.polygon)
    to_poly = polygon_to_shapely(to_room.polygon)
    orientations: tuple[RotationDeg, ...] = (
        (explicit_rot,) if explicit_rot is not None else _AUTO_ROTATIONS
    )

    selected: tuple[Point2D, RotationDeg] | None = None
    for rot in orientations:
        bounds = stair_anchor_bounds(
            from_room,
            to_room,
            width,
            run,
            rot,
            margin_m=margin,
            eps=tol,
        )
        if bounds is None:
            continue
        min_ax, min_ay, max_ax, max_ay = bounds

        if explicit_pos is not None:
            px, py = explicit_pos.x, explicit_pos.y
            if not (min_ax - tol <= px <= max_ax + tol and min_ay - tol <= py <= max_ay + tol):
                continue
            candidate_pos = Point2D(x=_normalize_zero(px), y=_normalize_zero(py))
        else:
            cx = _normalize_zero(min_ax + (max_ax - min_ax) * 0.5)
            cy = _normalize_zero(min_ay + (max_ay - min_ay) * 0.5)
            candidate_pos = Point2D(x=cx, y=cy)

        fp = stair_footprint(candidate_pos, width, run, rot)
        if polygon_covers(from_poly, fp, eps=tol) and polygon_covers(to_poly, fp, eps=tol):
            selected = (candidate_pos, rot)
            break

    if selected is None:
        return None

    chosen_pos, chosen_rot = selected
    stair = Stair(
        id=stair_id,
        shape=validated_shape,
        position=chosen_pos,
        rotation_deg=chosen_rot,
        width_m=width,
        run_m=run,
        from_floor_id=from_floor.id,
        to_floor_id=to_floor.id,
        stair_room_ids=[from_room.id, to_room.id],
        rise_m=chosen_rise,
    )

    issues = validate_stair_placement(
        stair,
        from_floor,
        to_floor,
        strict_rise=strict_rise,
        require_ascending=require_ascending,
        eps=tol,
    )
    if issues:
        raise ValueError(f"Generated stair {stair_id!r} failed validation: {'; '.join(issues)}")

    return stair


def attach_stair_to_floor(floor: Floor, stair: Stair) -> Floor:
    """Return a validated copy of ``floor`` with ``stair`` appended to ``stairs``.

    The stair remains stored only on ``from_floor``. Input ``floor`` and ``stair``
    are never mutated.
    """
    if not isinstance(stair.id, str) or not stair.id.strip():
        raise ValueError(f"Stair ID must be non-empty, got {stair.id!r}.")
    if stair.from_floor_id != floor.id:
        raise ValueError(
            f"Stair {stair.id!r} references from_floor_id {stair.from_floor_id!r}, "
            f"expected {floor.id!r}."
        )
    if any(existing.id == stair.id for existing in floor.stairs):
        raise ValueError(f"Stair {stair.id!r} already exists on floor {floor.id!r}.")

    payload = floor.model_dump()
    payload["stairs"] = [*payload["stairs"], stair.model_dump()]
    return Floor.model_validate(payload)
