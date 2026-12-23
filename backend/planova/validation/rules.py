"""Non-short-circuiting validation rules for Planova Building models."""

from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import ValidationError
from shapely.geometry import Polygon, box

from planova.schema.building import Building, Door, Floor, Wall
from planova.schema.common import EPS, Point2D, RoomType, WallKind
from planova.validation.geometry import (
    door_clearance_rect,
    furniture_footprint,
    is_axis_aligned_segment,
    opening_segment_endpoints,
    point_in_polygon,
    polygon_covers,
    polygon_to_shapely,
    polygons_overlap,
    segment_touches_polygon_boundary,
    signed_area,
    stair_footprint,
    wall_length,
)
from planova.validation.models import IssueCode, Severity, ValidationIssue, ValidationReport


def check_floor_order(building: Building) -> list[ValidationIssue]:
    """Check that floor levels start at 0, are unique, and strictly increase."""
    issues: list[ValidationIssue] = []
    if not building.floors:
        issues.append(
            ValidationIssue(
                code=IssueCode.FLOOR_ORDER,
                message="Building must contain at least one floor.",
                entity_ids=(building.id,),
            )
        )
        return issues

    levels = [floor.level for floor in building.floors]
    if levels[0] != 0:
        issues.append(
            ValidationIssue(
                code=IssueCode.FLOOR_ORDER,
                message=f"Ground floor must have level 0, got {levels[0]}.",
                floor_id=building.floors[0].id,
                entity_ids=(building.floors[0].id,),
            )
        )
    if levels != sorted(levels) or len(levels) != len(set(levels)):
        issues.append(
            ValidationIssue(
                code=IssueCode.FLOOR_ORDER,
                message=f"Floor levels must be unique and ordered upward, got {levels}.",
                entity_ids=tuple(floor.id for floor in building.floors),
            )
        )
    for prev, curr in zip(building.floors, building.floors[1:]):
        if curr.elevation_m <= prev.elevation_m + EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.FLOOR_ORDER,
                    severity=Severity.WARNING,
                    message=(
                        f"Floor {curr.id!r} elevation ({curr.elevation_m} m) is not above "
                        f"floor {prev.id!r} ({prev.elevation_m} m)."
                    ),
                    floor_id=curr.id,
                    entity_ids=(prev.id, curr.id),
                )
            )
    return issues


def check_unique_ids(building: Building) -> list[ValidationIssue]:
    """Rule 1: Verify every entity ID across the building is unique."""
    issues: list[ValidationIssue] = []
    seen: dict[str, str] = {}

    def _register(entity_id: str, label: str, floor_id: str | None = None) -> None:
        if entity_id in seen:
            issues.append(
                ValidationIssue(
                    code=IssueCode.DUPLICATE_ID,
                    message=f"Duplicate ID {entity_id!r} on {label} (already used on {seen[entity_id]}).",
                    floor_id=floor_id,
                    entity_ids=(entity_id,),
                )
            )
        else:
            seen[entity_id] = label

    _register(building.id, "building")
    for mat in building.materials:
        _register(mat.id, "material")
    for floor in building.floors:
        _register(floor.id, "floor", floor.id)
        for room in floor.rooms:
            _register(room.id, "room", floor.id)
            for item in room.furniture:
                _register(item.id, "furniture", floor.id)
            for light in room.lights:
                _register(light.id, "light", floor.id)
        for wall in floor.walls:
            _register(wall.id, "wall", floor.id)
        for door in floor.doors:
            _register(door.id, "door", floor.id)
        for window in floor.windows:
            _register(window.id, "window", floor.id)
        for stair in floor.stairs:
            _register(stair.id, "stair", floor.id)
    return issues


def check_material_refs(building: Building) -> list[ValidationIssue]:
    """Check that all material_id references resolve to Building.materials."""
    issues: list[ValidationIssue] = []
    material_ids = {mat.id for mat in building.materials}
    if building.roof is not None and building.roof.material_id not in material_ids:
        issues.append(
            ValidationIssue(
                code=IssueCode.MATERIAL_MISSING,
                message=f"Roof references unknown material_id {building.roof.material_id!r}.",
                entity_ids=(building.id, building.roof.material_id),
            )
        )
    for floor in building.floors:
        for room in floor.rooms:
            for field_name in ("floor_material_id", "wall_material_id", "ceiling_material_id"):
                mat_id = getattr(room, field_name)
                if mat_id is not None and mat_id not in material_ids:
                    issues.append(
                        ValidationIssue(
                            code=IssueCode.MATERIAL_MISSING,
                            message=(
                                f"Room {room.id!r} references unknown {field_name} {mat_id!r}."
                            ),
                            floor_id=floor.id,
                            entity_ids=(room.id, mat_id),
                        )
                    )
    return issues


def check_floor_rooms(floor: Floor, buildable: Polygon) -> tuple[dict[str, Polygon], list[ValidationIssue]]:
    """Rules 2 & 3: Check plot containment, non-overlap, and light placement."""
    issues: list[ValidationIssue] = []
    room_polys: dict[str, Polygon] = {}
    for room in floor.rooms:
        if len(room.polygon) != 4 or signed_area(room.polygon) <= EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.SCHEMA_INVALID,
                    message=f"Room {room.id!r} polygon must be a 4-corner CCW rectangle with positive area.",
                    floor_id=floor.id,
                    entity_ids=(room.id,),
                )
            )
            continue
        try:
            poly = polygon_to_shapely(room.polygon)
        except Exception as exc:  # pragma: no cover - defensive fault isolation
            issues.append(
                ValidationIssue(
                    code=IssueCode.SCHEMA_INVALID,
                    message=f"Room {room.id!r} polygon could not be constructed: {exc}",
                    floor_id=floor.id,
                    entity_ids=(room.id,),
                )
            )
            continue
        if not poly.is_valid or poly.area <= EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.SCHEMA_INVALID,
                    message=f"Room {room.id!r} polygon is invalid or degenerate.",
                    floor_id=floor.id,
                    entity_ids=(room.id,),
                )
            )
            continue
        room_polys[room.id] = poly
        if not polygon_covers(buildable, poly):
            issues.append(
                ValidationIssue(
                    code=IssueCode.ROOM_OUTSIDE_PLOT,
                    message=f"Room {room.id!r} lies outside the plot buildable area.",
                    floor_id=floor.id,
                    entity_ids=(room.id,),
                )
            )
        for light in room.lights:
            if not point_in_polygon(light.position, poly):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.LIGHT_OUTSIDE_ROOM,
                        severity=Severity.WARNING,
                        message=f"Light {light.id!r} lies outside room {room.id!r}.",
                        floor_id=floor.id,
                        entity_ids=(room.id, light.id),
                    )
                )

    rooms_with_polys = [room for room in floor.rooms if room.id in room_polys]
    for i in range(len(rooms_with_polys)):
        for j in range(i + 1, len(rooms_with_polys)):
            room_a, room_b = rooms_with_polys[i], rooms_with_polys[j]
            if polygons_overlap(room_polys[room_a.id], room_polys[room_b.id]):
                overlap_area = room_polys[room_a.id].intersection(room_polys[room_b.id]).area
                issues.append(
                    ValidationIssue(
                        code=IssueCode.ROOM_OVERLAP,
                        message=(
                            f"Rooms {room_a.id!r} and {room_b.id!r} overlap by "
                            f"{overlap_area:.4f} m2."
                        ),
                        floor_id=floor.id,
                        entity_ids=(room_a.id, room_b.id),
                    )
                )
    return room_polys, issues


def check_walls_and_refs(floor: Floor) -> list[ValidationIssue]:
    """Rule 4 & reference symmetry: Check wall validity and room_ids / wall_ids agreement."""
    issues: list[ValidationIssue] = []
    valid_walls: list[Wall] = []

    for wall in floor.walls:
        if not is_axis_aligned_segment(wall.start, wall.end) or wall.thickness_m <= EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.WALL_INVALID,
                    message=f"Wall {wall.id!r} must be axis-aligned with positive length and thickness.",
                    floor_id=floor.id,
                    entity_ids=(wall.id,),
                )
            )
            continue
        valid_walls.append(wall)

        if len(wall.room_ids) != len(set(wall.room_ids)):
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=f"Wall {wall.id!r} has duplicate entries in room_ids.",
                    floor_id=floor.id,
                    entity_ids=(wall.id,),
                )
            )
        expected_rooms = {
            room.id
            for room in floor.rooms
            if segment_touches_polygon_boundary(wall.start, wall.end, room.polygon)
        }
        actual_rooms = set(wall.room_ids)
        if actual_rooms != expected_rooms:
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=(
                        f"Wall {wall.id!r} room_ids {sorted(actual_rooms)} do not match "
                        f"geometry {sorted(expected_rooms)}."
                    ),
                    floor_id=floor.id,
                    entity_ids=(wall.id, *sorted(actual_rooms ^ expected_rooms)),
                )
            )

        if wall.kind == WallKind.EXTERIOR and len(expected_rooms) > 1:
            issues.append(
                ValidationIssue(
                    code=IssueCode.WALL_KIND_MISMATCH,
                    severity=Severity.WARNING,
                    message=(
                        f"Exterior wall {wall.id!r} touches {len(expected_rooms)} rooms "
                        f"({sorted(expected_rooms)})."
                    ),
                    floor_id=floor.id,
                    entity_ids=(wall.id,),
                )
            )
        elif wall.kind == WallKind.INTERIOR and len(expected_rooms) == 1:
            issues.append(
                ValidationIssue(
                    code=IssueCode.WALL_KIND_MISMATCH,
                    severity=Severity.WARNING,
                    message=(
                        f"Interior wall {wall.id!r} touches only 1 room ({sorted(expected_rooms)})."
                    ),
                    floor_id=floor.id,
                    entity_ids=(wall.id,),
                )
            )

    for room in floor.rooms:
        if len(room.wall_ids) != len(set(room.wall_ids)):
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=f"Room {room.id!r} has duplicate entries in wall_ids.",
                    floor_id=floor.id,
                    entity_ids=(room.id,),
                )
            )
        expected_walls = {
            wall.id
            for wall in valid_walls
            if segment_touches_polygon_boundary(wall.start, wall.end, room.polygon)
        }
        actual_walls = set(room.wall_ids)
        if actual_walls != expected_walls:
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=(
                        f"Room {room.id!r} wall_ids {sorted(actual_walls)} do not match "
                        f"geometry {sorted(expected_walls)}."
                    ),
                    floor_id=floor.id,
                    entity_ids=(room.id, *sorted(actual_walls ^ expected_walls)),
                )
            )
    return issues


def check_openings(floor: Floor) -> tuple[dict[str, list[Door]], list[ValidationIssue]]:
    """Rules 5 & 6: Check door/window wall references, fit, height, opening_ids, and overlaps."""
    issues: list[ValidationIssue] = []
    wall_map = {wall.id: wall for wall in floor.walls}
    room_ids = {room.id for room in floor.rooms}
    openings_by_wall: dict[str, list[tuple[float, float, str]]] = {w.id: [] for w in floor.walls}
    doors_by_wall: dict[str, list[Door]] = {w.id: [] for w in floor.walls}

    for door in floor.doors:
        wall = wall_map.get(door.wall_id)
        if wall is None:
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_OFF_WALL,
                    message=f"Door {door.id!r} references missing wall_id {door.wall_id!r}.",
                    floor_id=floor.id,
                    entity_ids=(door.id, door.wall_id),
                )
            )
            continue
        length = wall_length(wall.start, wall.end)
        start_m = door.offset_m - door.width_m * 0.5
        end_m = door.offset_m + door.width_m * 0.5
        if door.width_m <= EPS or length <= EPS or start_m < -EPS or end_m > length + EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_OFF_WALL,
                    message=f"Door {door.id!r} does not fit on wall {wall.id!r} (length {length:.3f} m).",
                    floor_id=floor.id,
                    entity_ids=(door.id, wall.id),
                )
            )
        if door.height_m <= EPS or door.height_m > floor.height_m + EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_HEIGHT,
                    message=f"Door {door.id!r} height ({door.height_m} m) is invalid for floor height ({floor.height_m} m).",
                    floor_id=floor.id,
                    entity_ids=(door.id,),
                )
            )
        if door.opens_into_room_id is not None:
            if door.opens_into_room_id not in room_ids or door.opens_into_room_id not in wall.room_ids:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.REF_MISMATCH,
                        message=(
                            f"Door {door.id!r} opens_into_room_id {door.opens_into_room_id!r} "
                            f"is not adjacent to wall {wall.id!r}."
                        ),
                        floor_id=floor.id,
                        entity_ids=(door.id, door.opens_into_room_id, wall.id),
                    )
                )
        openings_by_wall[wall.id].append((start_m, end_m, door.id))
        doors_by_wall[wall.id].append(door)

    for window in floor.windows:
        wall = wall_map.get(window.wall_id)
        if wall is None:
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_OFF_WALL,
                    message=f"Window {window.id!r} references missing wall_id {window.wall_id!r}.",
                    floor_id=floor.id,
                    entity_ids=(window.id, window.wall_id),
                )
            )
            continue
        length = wall_length(wall.start, wall.end)
        start_m = window.offset_m - window.width_m * 0.5
        end_m = window.offset_m + window.width_m * 0.5
        if window.width_m <= EPS or length <= EPS or start_m < -EPS or end_m > length + EPS:
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_OFF_WALL,
                    message=f"Window {window.id!r} does not fit on wall {wall.id!r} (length {length:.3f} m).",
                    floor_id=floor.id,
                    entity_ids=(window.id, wall.id),
                )
            )
        if (
            window.height_m <= EPS
            or window.sill_height_m < -EPS
            or window.sill_height_m + window.height_m > floor.height_m + EPS
        ):
            issues.append(
                ValidationIssue(
                    code=IssueCode.OPENING_HEIGHT,
                    message=f"Window {window.id!r} height/sill is invalid for floor height ({floor.height_m} m).",
                    floor_id=floor.id,
                    entity_ids=(window.id,),
                )
            )
        openings_by_wall[wall.id].append((start_m, end_m, window.id))

    for wall in floor.walls:
        if len(wall.opening_ids) != len(set(wall.opening_ids)):
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=f"Wall {wall.id!r} has duplicate entries in opening_ids.",
                    floor_id=floor.id,
                    entity_ids=(wall.id,),
                )
            )
        intervals = sorted(openings_by_wall[wall.id], key=lambda item: item[0])
        expected_ids = {item[2] for item in intervals}
        actual_ids = set(wall.opening_ids)
        if actual_ids != expected_ids:
            issues.append(
                ValidationIssue(
                    code=IssueCode.REF_MISMATCH,
                    message=(
                        f"Wall {wall.id!r} opening_ids {sorted(actual_ids)} do not match "
                        f"hosted openings {sorted(expected_ids)}."
                    ),
                    floor_id=floor.id,
                    entity_ids=(wall.id, *sorted(actual_ids ^ expected_ids)),
                )
            )
        for idx in range(1, len(intervals)):
            prev_end, prev_id = intervals[idx - 1][1], intervals[idx - 1][2]
            curr_start, curr_id = intervals[idx][0], intervals[idx][2]
            if curr_start < prev_end - EPS:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.OPENING_OVERLAP,
                        message=f"Openings {prev_id!r} and {curr_id!r} overlap on wall {wall.id!r}.",
                        floor_id=floor.id,
                        entity_ids=(wall.id, prev_id, curr_id),
                    )
                )

    return doors_by_wall, issues


def check_furniture(
    floor: Floor,
    room_polys: dict[str, Polygon],
    doors_by_wall: dict[str, list[Door]],
) -> list[ValidationIssue]:
    """Rule 8: Check furniture containment, collisions, height, and door clearances."""
    issues: list[ValidationIssue] = []
    wall_map = {wall.id: wall for wall in floor.walls}

    for room in floor.rooms:
        room_poly = room_polys.get(room.id)
        if room_poly is None:
            continue
        clearances: list[tuple[str, Polygon]] = []
        for wall_id in room.wall_ids:
            wall = wall_map.get(wall_id)
            if wall is None:
                continue
            for door in doors_by_wall.get(wall_id, []):
                seg = opening_segment_endpoints(wall.start, wall.end, door.offset_m, door.width_m)
                if seg is None:
                    continue
                d_start = Point2D(x=seg[0][0], y=seg[0][1])
                d_end = Point2D(x=seg[1][0], y=seg[1][1])
                if not segment_touches_polygon_boundary(d_start, d_end, room.polygon):
                    continue
                rect = door_clearance_rect(wall.start, wall.end, door.offset_m, door.width_m, room_poly)
                if rect is not None:
                    clearances.append((door.id, rect))

        footprints: list[tuple[str, Polygon]] = []
        for item in room.furniture:
            if item.room_id != room.id:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.FURNITURE_ROOM_MISMATCH,
                        message=f"Furniture {item.id!r} has room_id {item.room_id!r}, expected {room.id!r}.",
                        floor_id=floor.id,
                        entity_ids=(item.id, room.id),
                    )
                )
            if (
                item.size_m.width_m <= EPS
                or item.size_m.depth_m <= EPS
                or item.size_m.height_m <= EPS
                or item.rotation_deg not in (0, 90, 180, 270)
            ):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.SCHEMA_INVALID,
                        message=f"Furniture {item.id!r} has invalid dimensions or rotation.",
                        floor_id=floor.id,
                        entity_ids=(item.id, room.id),
                    )
                )
                continue
            if item.elevation_m + item.size_m.height_m > floor.height_m + EPS:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.FURNITURE_HEIGHT,
                        message=f"Furniture {item.id!r} exceeds floor height ({floor.height_m} m).",
                        floor_id=floor.id,
                        entity_ids=(item.id, room.id),
                    )
                )
            fp = furniture_footprint(item.position, item.size_m, item.rotation_deg)
            if not polygon_covers(room_poly, fp):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.FURNITURE_OUTSIDE_ROOM,
                        message=f"Furniture {item.id!r} lies outside room {room.id!r}.",
                        floor_id=floor.id,
                        entity_ids=(item.id, room.id),
                    )
                )
            for door_id, clearance in clearances:
                if polygons_overlap(fp, clearance):
                    issues.append(
                        ValidationIssue(
                            code=IssueCode.DOOR_BLOCKED,
                            message=f"Furniture {item.id!r} blocks clearance zone for door {door_id!r}.",
                            floor_id=floor.id,
                            entity_ids=(item.id, door_id, room.id),
                        )
                    )
            footprints.append((item.id, fp))

        for i in range(len(footprints)):
            for j in range(i + 1, len(footprints)):
                if polygons_overlap(footprints[i][1], footprints[j][1]):
                    issues.append(
                        ValidationIssue(
                            code=IssueCode.FURNITURE_COLLISION,
                            message=(
                                f"Furniture {footprints[i][0]!r} collides with "
                                f"{footprints[j][0]!r} in room {room.id!r}."
                            ),
                            floor_id=floor.id,
                            entity_ids=(footprints[i][0], footprints[j][0], room.id),
                        )
                    )
    return issues


def check_stairs(
    building: Building,
    room_polys_by_floor: dict[str, dict[str, Polygon]],
) -> list[ValidationIssue]:
    """Rule 9: Check stair floor references, staircase rooms, footprints, and rise warning."""
    issues: list[ValidationIssue] = []
    floor_map = {floor.id: floor for floor in building.floors}

    for floor in building.floors:
        from_rooms = {room.id: room for room in floor.rooms}
        for stair in floor.stairs:
            if stair.from_floor_id != floor.id:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=(
                            f"Stair {stair.id!r} is listed on floor {floor.id!r} but has "
                            f"from_floor_id {stair.from_floor_id!r}."
                        ),
                        floor_id=floor.id,
                        entity_ids=(stair.id, floor.id, stair.from_floor_id),
                    )
                )
            if stair.from_floor_id == stair.to_floor_id:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} must connect two distinct floors.",
                        floor_id=floor.id,
                        entity_ids=(stair.id, stair.from_floor_id),
                    )
                )
                continue
            if stair.width_m <= EPS or stair.run_m <= EPS or stair.rise_m <= EPS or stair.rotation_deg not in (0, 90, 180, 270):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} has invalid dimensions or rotation.",
                        floor_id=floor.id,
                        entity_ids=(stair.id,),
                    )
                )
                continue
            to_floor = floor_map.get(stair.to_floor_id)
            if to_floor is None:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} references missing to_floor_id {stair.to_floor_id!r}.",
                        floor_id=floor.id,
                        entity_ids=(stair.id, stair.to_floor_id),
                    )
                )
                continue

            expected_rise = abs(to_floor.elevation_m - floor.elevation_m)
            if abs(stair.rise_m - expected_rise) > EPS:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_RISE_MISMATCH,
                        severity=Severity.WARNING,
                        message=(
                            f"Stair {stair.id!r} rise_m ({stair.rise_m} m) differs from floor "
                            f"elevation difference ({expected_rise:.3f} m)."
                        ),
                        floor_id=floor.id,
                        entity_ids=(stair.id,),
                    )
                )

            if len(stair.stair_room_ids) != 2:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} must specify exactly 2 stair_room_ids.",
                        floor_id=floor.id,
                        entity_ids=(stair.id,),
                    )
                )
                continue

            from_room_id, to_room_id = stair.stair_room_ids
            if from_room_id == to_room_id:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} must reference two distinct staircase rooms.",
                        floor_id=floor.id,
                        entity_ids=(stair.id, from_room_id),
                    )
                )
                continue
            to_rooms = {room.id: room for room in to_floor.rooms}
            from_room = from_rooms.get(from_room_id)
            to_room = to_rooms.get(to_room_id)
            if from_room is None:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=(
                            f"Stair {stair.id!r} stair_room_ids[0] {from_room_id!r} not found "
                            f"on floor {floor.id!r}."
                        ),
                        floor_id=floor.id,
                        entity_ids=(stair.id, from_room_id),
                    )
                )
            if to_room is None:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=(
                            f"Stair {stair.id!r} stair_room_ids[1] {to_room_id!r} not found "
                            f"on floor {to_floor.id!r}."
                        ),
                        floor_id=to_floor.id,
                        entity_ids=(stair.id, to_room_id),
                    )
                )
            if from_room is None or to_room is None:
                continue

            if from_room.type != RoomType.STAIRCASE or to_room.type != RoomType.STAIRCASE:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=f"Stair {stair.id!r} stair_room_ids must both have type 'staircase'.",
                        floor_id=floor.id,
                        entity_ids=(stair.id, from_room_id, to_room_id),
                    )
                )

            fp = stair_footprint(stair.position, stair.width_m, stair.run_m, stair.rotation_deg)
            from_poly = room_polys_by_floor.get(floor.id, {}).get(from_room_id)
            to_poly = room_polys_by_floor.get(to_floor.id, {}).get(to_room_id)
            if from_poly is not None and not polygon_covers(from_poly, fp):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=(
                            f"Stair {stair.id!r} footprint lies outside room {from_room_id!r} "
                            f"on floor {floor.id!r}."
                        ),
                        floor_id=floor.id,
                        entity_ids=(stair.id, from_room_id),
                    )
                )
            if to_poly is not None and not polygon_covers(to_poly, fp):
                issues.append(
                    ValidationIssue(
                        code=IssueCode.STAIR_INVALID,
                        message=(
                            f"Stair {stair.id!r} footprint lies outside room {to_room_id!r} "
                            f"on floor {to_floor.id!r}."
                        ),
                        floor_id=to_floor.id,
                        entity_ids=(stair.id, to_room_id),
                    )
                )
    return issues


def check_reachability(building: Building) -> list[ValidationIssue]:
    """Rule 7: Verify every room has a door and is reachable from a ground-floor entrance."""
    if not building.floors:
        return []

    issues: list[ValidationIssue] = []
    all_rooms: dict[str, str] = {}
    adjacency: dict[str, set[str]] = {}
    rooms_with_doors: set[str] = set()
    entrance_rooms: set[str] = set()

    for floor in building.floors:
        for room in floor.rooms:
            all_rooms[room.id] = floor.id
            adjacency[room.id] = set()

    for floor in building.floors:
        wall_map = {wall.id: wall for wall in floor.walls}
        for door in floor.doors:
            wall = wall_map.get(door.wall_id)
            if wall is None:
                continue
            seg = opening_segment_endpoints(wall.start, wall.end, door.offset_m, door.width_m)
            if seg is None:
                continue
            d_start = Point2D(x=seg[0][0], y=seg[0][1])
            d_end = Point2D(x=seg[1][0], y=seg[1][1])
            touching = [
                room.id
                for room in floor.rooms
                if segment_touches_polygon_boundary(d_start, d_end, room.polygon)
            ]
            for rid in touching:
                rooms_with_doors.add(rid)
            if len(touching) >= 2:
                for i in range(len(touching)):
                    for j in range(i + 1, len(touching)):
                        adjacency[touching[i]].add(touching[j])
                        adjacency[touching[j]].add(touching[i])
            elif len(touching) == 1 and floor.level == 0 and wall.kind == WallKind.EXTERIOR:
                entrance_rooms.add(touching[0])
        for stair in floor.stairs:
            if len(stair.stair_room_ids) != 2:
                continue
            r_from, r_to = stair.stair_room_ids
            if r_from in adjacency and r_to in adjacency and r_from != r_to:
                adjacency[r_from].add(r_to)
                adjacency[r_to].add(r_from)

    for room_id in sorted(all_rooms):
        if room_id not in rooms_with_doors:
            issues.append(
                ValidationIssue(
                    code=IssueCode.ROOM_NO_DOOR,
                    message=f"Room {room_id!r} has no door.",
                    floor_id=all_rooms[room_id],
                    entity_ids=(room_id,),
                )
            )

    if not entrance_rooms:
        issues.append(
            ValidationIssue(
                code=IssueCode.NO_ENTRANCE,
                message="Building must have at least one exterior entrance door on floor level 0.",
                entity_ids=(building.id,),
            )
        )
        return issues

    visited: set[str] = set(entrance_rooms)
    queue: deque[str] = deque(sorted(entrance_rooms))
    while queue:
        current = queue.popleft()
        for neighbor in sorted(adjacency[current]):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    for room_id in sorted(set(all_rooms) - visited):
        issues.append(
            ValidationIssue(
                code=IssueCode.UNREACHABLE_ROOM,
                message=f"Room {room_id!r} is unreachable from the entrance.",
                floor_id=all_rooms[room_id],
                entity_ids=(room_id,),
            )
        )
    return issues


def validate_building(building: Building) -> ValidationReport:
    """Run all validation rules on a Building and return every error and warning."""
    issues: list[ValidationIssue] = []
    issues.extend(check_floor_order(building))
    issues.extend(check_unique_ids(building))
    issues.extend(check_material_refs(building))

    plot = building.plot
    min_x = plot.setbacks_m.left
    max_x = plot.width_m - plot.setbacks_m.right
    min_y = plot.setbacks_m.front
    max_y = plot.length_m - plot.setbacks_m.back
    if max_x <= min_x + EPS or max_y <= min_y + EPS:
        issues.append(
            ValidationIssue(
                code=IssueCode.SCHEMA_INVALID,
                message="Plot setbacks leave no positive buildable area.",
                entity_ids=(building.id,),
            )
        )
        buildable_poly: Polygon | None = None
    else:
        buildable_poly = box(min_x, min_y, max_x, max_y)

    room_polys_by_floor: dict[str, dict[str, Polygon]] = {}
    for floor in building.floors:
        if buildable_poly is not None:
            room_polys, room_issues = check_floor_rooms(floor, buildable_poly)
            issues.extend(room_issues)
        else:
            room_polys = {
                room.id: polygon_to_shapely(room.polygon)
                for room in floor.rooms
                if len(room.polygon) == 4 and signed_area(room.polygon) > EPS
            }
        room_polys_by_floor[floor.id] = room_polys
        issues.extend(check_walls_and_refs(floor))
        doors_by_wall, opening_issues = check_openings(floor)
        issues.extend(opening_issues)
        issues.extend(check_furniture(floor, room_polys, doors_by_wall))

    issues.extend(check_stairs(building, room_polys_by_floor))
    issues.extend(check_reachability(building))
    return ValidationReport(issues=issues)


def validate_building_dict(data: Any) -> ValidationReport:
    """Validate a raw dict against Building schema, returning structured issues on failure."""
    try:
        building = Building.model_validate(data)
    except ValidationError as exc:
        issues: list[ValidationIssue] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"])
            msg = f"{loc}: {err['msg']}" if loc else err["msg"]
            issues.append(
                ValidationIssue(
                    code=IssueCode.SCHEMA_INVALID,
                    severity=Severity.ERROR,
                    message=msg,
                )
            )
        return ValidationReport(issues=issues)
    return validate_building(building)
