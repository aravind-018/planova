"""Pydantic schema and geometric invariants for the Planova Building model."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Literal

from pydantic import Field, computed_field, field_validator, model_validator
from shapely.geometry import Polygon, box

from planova.schema.common import (
    DOOR_CLEARANCE_M,
    EPS,
    HEX_COLOUR_RE,
    SCHEMA_VERSION,
    DoorSwing,
    LightType,
    MaterialKind,
    PlanovaModel,
    Point2D,
    Rect,
    RoofType,
    RotationDeg,
    Setbacks,
    Size3D,
    StairShape,
    WallKind,
)
from planova.schema.common import RoomType


def _validate_hex_colour(value: str) -> str:
    """Ensure colour strings use #RRGGBB hex format."""
    if not HEX_COLOUR_RE.match(value):
        raise ValueError(f"Colour must be a 6-digit hex string (#RRGGBB), got {value!r}.")
    return value


def _polygon_to_shapely(points: list[Point2D]) -> Polygon:
    """Convert a list of Point2D corners into a Shapely Polygon."""
    return Polygon([(pt.x, pt.y) for pt in points])


def _signed_area(points: list[Point2D]) -> float:
    """Compute signed area via the shoelace formula (positive for CCW)."""
    total = 0.0
    count = len(points)
    for i in range(count):
        a = points[i]
        b = points[(i + 1) % count]
        total += a.x * b.y - b.x * a.y
    return total * 0.5


def _wall_length(wall: Wall) -> float:
    """Return Euclidean length of a wall segment in metres."""
    return math.hypot(wall.end.x - wall.start.x, wall.end.y - wall.start.y)


def _segment_touches_polygon_boundary(wall: Wall, polygon: list[Point2D]) -> bool:
    """Return True if a wall shares a positive-length collinear edge with a room."""
    wx1, wy1 = wall.start.x, wall.start.y
    wx2, wy2 = wall.end.x, wall.end.y
    wall_is_horiz = abs(wy1 - wy2) <= EPS
    w_min, w_max = (min(wx1, wx2), max(wx1, wx2)) if wall_is_horiz else (min(wy1, wy2), max(wy1, wy2))
    w_const = wy1 if wall_is_horiz else wx1

    count = len(polygon)
    for i in range(count):
        a = polygon[i]
        b = polygon[(i + 1) % count]
        edge_is_horiz = abs(a.y - b.y) <= EPS
        if edge_is_horiz != wall_is_horiz:
            continue
        e_const = a.y if edge_is_horiz else a.x
        if abs(w_const - e_const) > EPS:
            continue
        e_min, e_max = (min(a.x, b.x), max(a.x, b.x)) if edge_is_horiz else (min(a.y, b.y), max(a.y, b.y))
        if min(w_max, e_max) - max(w_min, e_min) > EPS:
            return True
    return False


def _furniture_footprint(item: Furniture) -> Polygon:
    """Return the axis-aligned 2D footprint polygon of a furniture item."""
    if item.rotation_deg in (0, 180):
        half_w = item.size_m.width_m * 0.5
        half_d = item.size_m.depth_m * 0.5
    else:
        half_w = item.size_m.depth_m * 0.5
        half_d = item.size_m.width_m * 0.5
    return box(
        item.position.x - half_w,
        item.position.y - half_d,
        item.position.x + half_w,
        item.position.y + half_d,
    )


def _stair_footprint(stair: Stair) -> Polygon:
    """Return the axis-aligned 2D footprint polygon of a staircase."""
    if stair.rotation_deg in (0, 180):
        size_x, size_y = stair.width_m, stair.run_m
    else:
        size_x, size_y = stair.run_m, stair.width_m
    return box(
        stair.position.x,
        stair.position.y,
        stair.position.x + size_x,
        stair.position.y + size_y,
    )


def _door_clearance_rect(wall: Wall, door: Door, room_poly: Polygon) -> Polygon | None:
    """Build the rectangular clearance zone extending from a door into an adjacent room."""
    length = _wall_length(wall)
    ux = (wall.end.x - wall.start.x) / length
    uy = (wall.end.y - wall.start.y) / length
    nx, ny = -uy, ux

    cx = wall.start.x + ux * door.offset_m
    cy = wall.start.y + uy * door.offset_m
    centroid = room_poly.centroid
    dot = (centroid.x - cx) * nx + (centroid.y - cy) * ny
    if abs(dot) <= EPS:
        return None
    sign = 1.0 if dot > 0 else -1.0
    in_x, in_y = nx * sign, ny * sign

    d1 = door.offset_m - door.width_m * 0.5
    d2 = door.offset_m + door.width_m * 0.5
    p1 = (wall.start.x + ux * d1, wall.start.y + uy * d1)
    p2 = (wall.start.x + ux * d2, wall.start.y + uy * d2)
    p3 = (p2[0] + in_x * DOOR_CLEARANCE_M, p2[1] + in_y * DOOR_CLEARANCE_M)
    p4 = (p1[0] + in_x * DOOR_CLEARANCE_M, p1[1] + in_y * DOOR_CLEARANCE_M)
    return Polygon([p1, p2, p3, p4])


class Material(PlanovaModel):
    """Surface material definition used by architectural elements."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: MaterialKind
    colour: str
    texture: str | None = None

    @field_validator("colour")
    @classmethod
    def _check_colour(cls, value: str) -> str:
        return _validate_hex_colour(value)


class Light(PlanovaModel):
    """Interior lighting fixture inside a room."""

    id: str = Field(min_length=1)
    type: LightType
    position: Point2D
    intensity: float = Field(gt=0)
    colour: str = "#FFFFFF"

    @field_validator("colour")
    @classmethod
    def _check_colour(cls, value: str) -> str:
        return _validate_hex_colour(value)


class Furniture(PlanovaModel):
    """Placed furniture item inside a room."""

    id: str = Field(min_length=1)
    catalog_id: str = Field(min_length=1)
    room_id: str = Field(min_length=1)
    position: Point2D
    elevation_m: float = Field(default=0.0, ge=0)
    rotation_deg: RotationDeg = 0
    size_m: Size3D
    material_overrides: dict[str, str] | None = None


class Door(PlanovaModel):
    """Door opening hosted on a wall segment."""

    id: str = Field(min_length=1)
    wall_id: str = Field(min_length=1)
    offset_m: float = Field(ge=0)
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    swing: DoorSwing
    opens_into_room_id: str | None = None


class Window(PlanovaModel):
    """Window opening hosted on a wall segment."""

    id: str = Field(min_length=1)
    wall_id: str = Field(min_length=1)
    offset_m: float = Field(ge=0)
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    sill_height_m: float = Field(ge=0)


class Wall(PlanovaModel):
    """Axis-aligned wall segment with positive length and thickness."""

    id: str = Field(min_length=1)
    start: Point2D
    end: Point2D
    thickness_m: float = Field(gt=0)
    kind: WallKind
    room_ids: list[str] = Field(default_factory=list)
    opening_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_axis_aligned(self) -> Wall:
        dx = abs(self.end.x - self.start.x)
        dy = abs(self.end.y - self.start.y)
        if dx <= EPS and dy <= EPS:
            raise ValueError(f"Wall {self.id!r} must have positive length.")
        if dx > EPS and dy > EPS:
            raise ValueError(f"Wall {self.id!r} must be axis-aligned.")
        return self


class Stair(PlanovaModel):
    """Staircase connecting two floors via one staircase room on each floor."""

    id: str = Field(min_length=1)
    shape: StairShape
    position: Point2D
    rotation_deg: RotationDeg = 0
    width_m: float = Field(gt=0)
    run_m: float = Field(gt=0)
    from_floor_id: str = Field(min_length=1)
    to_floor_id: str = Field(min_length=1)
    stair_room_ids: list[str] = Field(min_length=2, max_length=2)
    rise_m: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_distinct_endpoints(self) -> Stair:
        if self.from_floor_id == self.to_floor_id:
            raise ValueError(f"Stair {self.id!r} must connect two distinct floors.")
        if self.stair_room_ids[0] == self.stair_room_ids[1]:
            raise ValueError(f"Stair {self.id!r} must reference two distinct staircase rooms.")
        return self


class Room(PlanovaModel):
    """Enclosed rectangular room on a floor with derived area."""

    id: str = Field(min_length=1)
    type: RoomType
    name: str = Field(min_length=1)
    polygon: list[Point2D]
    wall_ids: list[str] = Field(default_factory=list)
    floor_material_id: str | None = None
    wall_material_id: str | None = None
    ceiling_material_id: str | None = None
    furniture: list[Furniture] = Field(default_factory=list)
    lights: list[Light] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "area_m2" in data:
            return {k: v for k, v in data.items() if k != "area_m2"}
        return data

    @model_validator(mode="after")
    def _validate_ccw_rectangle(self) -> Room:
        if len(self.polygon) != 4:
            raise ValueError(f"Room {self.id!r} polygon must have exactly 4 corners.")
        if _signed_area(self.polygon) <= EPS:
            raise ValueError(f"Room {self.id!r} polygon must be counter-clockwise with positive area.")
        for i in range(4):
            a = self.polygon[i]
            b = self.polygon[(i + 1) % 4]
            dx = abs(b.x - a.x)
            dy = abs(b.y - a.y)
            if (dx <= EPS and dy <= EPS) or (dx > EPS and dy > EPS):
                raise ValueError(f"Room {self.id!r} polygon must be an axis-aligned rectangle.")
        poly = _polygon_to_shapely(self.polygon)
        min_x, min_y, max_x, max_y = poly.bounds
        if abs(poly.area - (max_x - min_x) * (max_y - min_y)) > EPS:
            raise ValueError(f"Room {self.id!r} polygon must form a valid rectangle.")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def area_m2(self) -> float:
        """Derived floor area in square metres computed from the polygon."""
        return round(_polygon_to_shapely(self.polygon).area, 6)


class Floor(PlanovaModel):
    """Single building storey ordered upward from level 0."""

    id: str = Field(min_length=1)
    level: int = Field(ge=0)
    elevation_m: float = Field(ge=0)
    height_m: float = Field(gt=0)
    rooms: list[Room] = Field(default_factory=list)
    walls: list[Wall] = Field(default_factory=list)
    doors: list[Door] = Field(default_factory=list)
    windows: list[Window] = Field(default_factory=list)
    stairs: list[Stair] = Field(default_factory=list)


class Roof(PlanovaModel):
    """Roof specification covering the building."""

    type: RoofType
    pitch_deg: float = Field(default=0.0, ge=0, lt=90)
    overhang_m: float = Field(default=0.0, ge=0)
    material_id: str = Field(min_length=1)


class Plot(PlanovaModel):
    """Rectangular land plot with setbacks and derived buildable area."""

    width_m: float = Field(gt=0)
    length_m: float = Field(gt=0)
    setbacks_m: Setbacks = Field(default_factory=Setbacks)

    @model_validator(mode="before")
    @classmethod
    def _strip_derived_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "buildable_area" in data:
            return {k: v for k, v in data.items() if k != "buildable_area"}
        return data

    @model_validator(mode="after")
    def _validate_buildable_extent(self) -> Plot:
        min_x = self.setbacks_m.left
        max_x = self.width_m - self.setbacks_m.right
        min_y = self.setbacks_m.front
        max_y = self.length_m - self.setbacks_m.back
        if max_x <= min_x + EPS or max_y <= min_y + EPS:
            raise ValueError("Plot setbacks leave no positive buildable area.")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def buildable_area(self) -> Rect:
        """Derived buildable rectangle after subtracting plot setbacks."""
        return Rect(
            min_x=round(self.setbacks_m.left, 6),
            min_y=round(self.setbacks_m.front, 6),
            max_x=round(self.width_m - self.setbacks_m.right, 6),
            max_y=round(self.length_m - self.setbacks_m.back, 6),
        )


def _check_unique_ids(building: Building) -> None:
    seen: set[str] = set()

    def _register(entity_id: str, label: str) -> None:
        if entity_id in seen:
            raise ValueError(f"Duplicate ID {entity_id!r} found on {label}.")
        seen.add(entity_id)

    _register(building.id, "building")
    for mat in building.materials:
        _register(mat.id, "material")
    for floor in building.floors:
        _register(floor.id, "floor")
        for room in floor.rooms:
            _register(room.id, "room")
            for item in room.furniture:
                _register(item.id, "furniture")
            for light in room.lights:
                _register(light.id, "light")
        for wall in floor.walls:
            _register(wall.id, "wall")
        for door in floor.doors:
            _register(door.id, "door")
        for window in floor.windows:
            _register(window.id, "window")
        for stair in floor.stairs:
            _register(stair.id, "stair")


def _check_material_refs(building: Building) -> None:
    material_ids = {m.id for m in building.materials}
    if building.roof is not None and building.roof.material_id not in material_ids:
        raise ValueError(f"Roof references unknown material_id {building.roof.material_id!r}.")
    for floor in building.floors:
        for room in floor.rooms:
            for field_name in ("floor_material_id", "wall_material_id", "ceiling_material_id"):
                mat_id = getattr(room, field_name)
                if mat_id is not None and mat_id not in material_ids:
                    raise ValueError(
                        f"Room {room.id!r} references unknown {field_name} {mat_id!r}."
                    )


def _check_floor_rooms_and_walls(floor: Floor, buildable: Polygon) -> dict[str, Polygon]:
    room_polys: dict[str, Polygon] = {}
    rooms = floor.rooms
    for room in rooms:
        poly = _polygon_to_shapely(room.polygon)
        room_polys[room.id] = poly
        if not buildable.buffer(EPS).covers(poly):
            raise ValueError(f"Room {room.id!r} on floor {floor.id!r} lies outside buildable area.")

    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            overlap_area = room_polys[rooms[i].id].intersection(room_polys[rooms[j].id]).area
            if overlap_area > EPS:
                raise ValueError(
                    f"Rooms {rooms[i].id!r} and {rooms[j].id!r} overlap on floor {floor.id!r} "
                    f"by {overlap_area:.4f} m2."
                )

    for wall in floor.walls:
        if len(wall.room_ids) != len(set(wall.room_ids)):
            raise ValueError(f"Wall {wall.id!r} has duplicate entries in room_ids.")
        expected_rooms = {
            room.id for room in rooms if _segment_touches_polygon_boundary(wall, room.polygon)
        }
        actual_rooms = set(wall.room_ids)
        if actual_rooms != expected_rooms:
            raise ValueError(
                f"Wall {wall.id!r} room_ids {sorted(actual_rooms)} do not match geometry "
                f"{sorted(expected_rooms)}."
            )

    for room in rooms:
        if len(room.wall_ids) != len(set(room.wall_ids)):
            raise ValueError(f"Room {room.id!r} has duplicate entries in wall_ids.")
        expected_walls = {
            wall.id for wall in floor.walls if _segment_touches_polygon_boundary(wall, room.polygon)
        }
        actual_walls = set(room.wall_ids)
        if actual_walls != expected_walls:
            raise ValueError(
                f"Room {room.id!r} wall_ids {sorted(actual_walls)} do not match geometry "
                f"{sorted(expected_walls)}."
            )

    return room_polys


def _check_openings(floor: Floor) -> dict[str, list[Door]]:
    wall_map = {w.id: w for w in floor.walls}
    room_ids = {r.id for r in floor.rooms}
    openings_by_wall: dict[str, list[tuple[float, float, str]]] = {w.id: [] for w in floor.walls}
    doors_by_wall: dict[str, list[Door]] = {w.id: [] for w in floor.walls}

    for door in floor.doors:
        wall = wall_map.get(door.wall_id)
        if wall is None:
            raise ValueError(f"Door {door.id!r} references missing wall_id {door.wall_id!r}.")
        wall_len = _wall_length(wall)
        start_m = door.offset_m - door.width_m * 0.5
        end_m = door.offset_m + door.width_m * 0.5
        if start_m < -EPS or end_m > wall_len + EPS:
            raise ValueError(
                f"Door {door.id!r} does not fit on wall {wall.id!r} (length {wall_len:.3f} m)."
            )
        if door.height_m > floor.height_m + EPS:
            raise ValueError(f"Door {door.id!r} height exceeds floor {floor.id!r} height.")
        if door.opens_into_room_id is not None:
            if door.opens_into_room_id not in room_ids:
                raise ValueError(
                    f"Door {door.id!r} opens_into_room_id {door.opens_into_room_id!r} not found."
                )
            if door.opens_into_room_id not in wall.room_ids:
                raise ValueError(
                    f"Door {door.id!r} opens_into_room_id {door.opens_into_room_id!r} "
                    f"is not adjacent to wall {wall.id!r}."
                )
        openings_by_wall[wall.id].append((start_m, end_m, door.id))
        doors_by_wall[wall.id].append(door)

    for window in floor.windows:
        wall = wall_map.get(window.wall_id)
        if wall is None:
            raise ValueError(
                f"Window {window.id!r} references missing wall_id {window.wall_id!r}."
            )
        wall_len = _wall_length(wall)
        start_m = window.offset_m - window.width_m * 0.5
        end_m = window.offset_m + window.width_m * 0.5
        if start_m < -EPS or end_m > wall_len + EPS:
            raise ValueError(
                f"Window {window.id!r} does not fit on wall {wall.id!r} (length {wall_len:.3f} m)."
            )
        if window.sill_height_m + window.height_m > floor.height_m + EPS:
            raise ValueError(f"Window {window.id!r} exceeds floor {floor.id!r} height.")
        openings_by_wall[wall.id].append((start_m, end_m, window.id))

    for wall in floor.walls:
        if len(wall.opening_ids) != len(set(wall.opening_ids)):
            raise ValueError(f"Wall {wall.id!r} has duplicate entries in opening_ids.")
        intervals = sorted(openings_by_wall[wall.id], key=lambda item: item[0])
        expected_ids = {item[2] for item in intervals}
        actual_ids = set(wall.opening_ids)
        if actual_ids != expected_ids:
            raise ValueError(
                f"Wall {wall.id!r} opening_ids {sorted(actual_ids)} do not match hosted openings "
                f"{sorted(expected_ids)}."
            )
        for idx in range(1, len(intervals)):
            prev_end, prev_id = intervals[idx - 1][1], intervals[idx - 1][2]
            curr_start, curr_id = intervals[idx][0], intervals[idx][2]
            if curr_start < prev_end - EPS:
                raise ValueError(
                    f"Openings {prev_id!r} and {curr_id!r} overlap on wall {wall.id!r}."
                )

    return doors_by_wall


def _check_furniture(
    floor: Floor,
    room_polys: dict[str, Polygon],
    doors_by_wall: dict[str, list[Door]],
) -> None:
    wall_map = {w.id: w for w in floor.walls}
    for room in floor.rooms:
        room_poly = room_polys[room.id]
        clearances: list[tuple[str, Polygon]] = []
        for wall_id in room.wall_ids:
            wall = wall_map[wall_id]
            for door in doors_by_wall.get(wall_id, []):
                rect = _door_clearance_rect(wall, door, room_poly)
                if rect is not None:
                    clearances.append((door.id, rect))

        footprints: list[tuple[str, Polygon]] = []
        for item in room.furniture:
            if item.room_id != room.id:
                raise ValueError(
                    f"Furniture {item.id!r} has room_id {item.room_id!r}, expected {room.id!r}."
                )
            if item.elevation_m + item.size_m.height_m > floor.height_m + EPS:
                raise ValueError(
                    f"Furniture {item.id!r} exceeds floor {floor.id!r} height."
                )
            fp = _furniture_footprint(item)
            if not room_poly.buffer(EPS).covers(fp):
                raise ValueError(
                    f"Furniture {item.id!r} lies outside room {room.id!r}."
                )
            for door_id, clearance in clearances:
                if fp.intersection(clearance).area > EPS:
                    raise ValueError(
                        f"Furniture {item.id!r} blocks clearance zone for door {door_id!r}."
                    )
            footprints.append((item.id, fp))

        for i in range(len(footprints)):
            for j in range(i + 1, len(footprints)):
                if footprints[i][1].intersection(footprints[j][1]).area > EPS:
                    raise ValueError(
                        f"Furniture {footprints[i][0]!r} collides with {footprints[j][0]!r} "
                        f"in room {room.id!r}."
                    )


def _check_stairs(building: Building, room_polys_by_floor: dict[str, dict[str, Polygon]]) -> None:
    floor_map = {f.id: f for f in building.floors}
    for floor in building.floors:
        for stair in floor.stairs:
            if stair.from_floor_id != floor.id:
                raise ValueError(
                    f"Stair {stair.id!r} is listed on floor {floor.id!r} but has "
                    f"from_floor_id {stair.from_floor_id!r}."
                )
            to_floor = floor_map.get(stair.to_floor_id)
            if to_floor is None:
                raise ValueError(
                    f"Stair {stair.id!r} references missing to_floor_id {stair.to_floor_id!r}."
                )
            from_rooms = {r.id: r for r in floor.rooms}
            to_rooms = {r.id: r for r in to_floor.rooms}
            from_room_id, to_room_id = stair.stair_room_ids
            from_room = from_rooms.get(from_room_id)
            to_room = to_rooms.get(to_room_id)
            if from_room is None:
                raise ValueError(
                    f"Stair {stair.id!r} stair_room_ids[0] {from_room_id!r} not found on "
                    f"floor {floor.id!r}."
                )
            if to_room is None:
                raise ValueError(
                    f"Stair {stair.id!r} stair_room_ids[1] {to_room_id!r} not found on "
                    f"floor {to_floor.id!r}."
                )
            if from_room.type != RoomType.STAIRCASE or to_room.type != RoomType.STAIRCASE:
                raise ValueError(
                    f"Stair {stair.id!r} stair_room_ids must both have type 'staircase'."
                )
            fp = _stair_footprint(stair)
            if not room_polys_by_floor[floor.id][from_room_id].buffer(EPS).covers(fp):
                raise ValueError(
                    f"Stair {stair.id!r} footprint lies outside room {from_room_id!r} "
                    f"on floor {floor.id!r}."
                )
            if not room_polys_by_floor[to_floor.id][to_room_id].buffer(EPS).covers(fp):
                raise ValueError(
                    f"Stair {stair.id!r} footprint lies outside room {to_room_id!r} "
                    f"on floor {to_floor.id!r}."
                )


def _check_reachability(building: Building) -> None:
    if not building.floors:
        return

    all_rooms: set[str] = set()
    adjacency: dict[str, set[str]] = {}
    rooms_with_doors: set[str] = set()
    entrance_rooms: set[str] = set()

    for floor in building.floors:
        for room in floor.rooms:
            all_rooms.add(room.id)
            adjacency[room.id] = set()

    for floor in building.floors:
        wall_map = {w.id: w for w in floor.walls}
        for door in floor.doors:
            wall = wall_map[door.wall_id]
            for rid in wall.room_ids:
                rooms_with_doors.add(rid)
            if len(wall.room_ids) == 2:
                a, b = wall.room_ids
                adjacency[a].add(b)
                adjacency[b].add(a)
            elif floor.level == 0 and wall.kind == WallKind.EXTERIOR and wall.room_ids:
                entrance_rooms.add(wall.room_ids[0])
        for stair in floor.stairs:
            r_from, r_to = stair.stair_room_ids
            adjacency[r_from].add(r_to)
            adjacency[r_to].add(r_from)

    for room_id in sorted(all_rooms):
        if room_id not in rooms_with_doors:
            raise ValueError(f"Room {room_id!r} has no door.")

    if not entrance_rooms:
        raise ValueError("Building must have at least one exterior entrance door on floor level 0.")

    visited: set[str] = set(entrance_rooms)
    queue: deque[str] = deque(entrance_rooms)
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    unreachable = sorted(all_rooms - visited)
    if unreachable:
        raise ValueError(f"Unreachable rooms from entrance: {unreachable}.")


class Building(PlanovaModel):
    """Single source of truth for a Planova residential building design."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    schema_version: str = SCHEMA_VERSION
    units: Literal["metres"] = "metres"
    plot: Plot
    floors: list[Floor] = Field(min_length=1)
    roof: Roof | None = None
    materials: list[Material] = Field(default_factory=list)
    style: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_building(self) -> Building:
        levels = [f.level for f in self.floors]
        if levels != sorted(levels) or len(levels) != len(set(levels)):
            raise ValueError("Floors must have unique levels ordered from ground upward.")
        if levels[0] != 0:
            raise ValueError("Ground floor must have level 0.")

        _check_unique_ids(self)
        _check_material_refs(self)

        ba = self.plot.buildable_area
        buildable_poly = box(ba.min_x, ba.min_y, ba.max_x, ba.max_y)
        room_polys_by_floor: dict[str, dict[str, Polygon]] = {}
        for floor in self.floors:
            room_polys = _check_floor_rooms_and_walls(floor, buildable_poly)
            room_polys_by_floor[floor.id] = room_polys
            doors_by_wall = _check_openings(floor)
            _check_furniture(floor, room_polys, doors_by_wall)

        _check_stairs(self, room_polys_by_floor)
        _check_reachability(self)
        return self
