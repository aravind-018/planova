# Planova Schemas

Two schemas matter:

1. **Requirements**: what the user wants. Produced by the LLM, validated by Pydantic.
2. **Building model**: the actual design. Produced by the layout engine, edited by the user, read by 2D and 3D. This is the single source of truth.

All lengths are in metres, areas in square metres, angles in degrees. See ARCHITECTURE.md for the coordinate system.

---

## 1. Requirements

Fields the LLM fills in. Anything unknown is `null`, and the system asks a follow-up question for required fields.

| Field | Type | Notes |
|-------|------|-------|
| `plot.width_m` | number | Required. East-west size. |
| `plot.length_m` | number | Required. North-south size. |
| `plot.facing` | enum: north, south, east, west, null | Direction of the main entrance side. |
| `floors` | integer | Number of storeys. Default 1. |
| `rooms` | list | See below. |
| `adjacency_preferences` | list | Pairs such as kitchen next to dining. |
| `style` | enum or null | modern, traditional, minimalist, and so on. |
| `notes` | string | Free text the system could not map to a field. |

Each item in `rooms`:

| Field | Type | Notes |
|-------|------|-------|
| `type` | enum | bedroom, bathroom, kitchen, living, dining, hall, staircase, study, pooja, balcony, store, utility, garage, other |
| `count` | integer | How many of this type. |
| `floor` | integer or null | Preferred floor, if stated. |
| `preferred_area_m2` | number or null | Preferred size, if stated. |
| `preferred_direction` | enum or null | For example kitchen in the south-east. |
| `attached_to` | string or null | For example attached bathroom for a bedroom. |

Example intent: "3 bedrooms, 2 bathrooms, living room, kitchen" becomes a `rooms` list with counts, and `plot` filled from the stated size.

---

## 2. Building model

### Top level: `Building`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Unique. |
| `name` | string | |
| `schema_version` | string | For future migrations. |
| `units` | string | Always "metres". |
| `plot` | Plot | |
| `floors` | list of Floor | Ordered from ground upward. |
| `roof` | Roof or null | |
| `materials` | list of Material | Library used by the building. |
| `style` | string or null | Interior style tag. |
| `metadata` | object | Created/updated times, generator info, scores. |

### `Plot`

| Field | Type | Notes |
|-------|------|-------|
| `width_m`, `length_m` | number | Rectangle size. |
| `setbacks_m` | object | Distance to leave free on each side: front, back, left, right. |
| `buildable_area` | rectangle | Derived from plot and setbacks. |

### `Floor`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Example `floor_00`. |
| `level` | integer | 0 for ground. |
| `elevation_m` | number | Height of the floor surface above ground. |
| `height_m` | number | Floor-to-ceiling height. |
| `rooms` | list of Room | |
| `walls` | list of Wall | |
| `doors`, `windows` | lists | |
| `stairs` | list of Stair | |

### `Room`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Example `room_001`. |
| `type` | enum | Same list as requirements. |
| `name` | string | Display name, for example "Master Bedroom". |
| `polygon` | list of points | Rectangle corners in metres, counter-clockwise. |
| `area_m2` | number | Derived. Do not store separately in editors. |
| `wall_ids` | list | Walls bounding the room. |
| `floor_material_id` | string or null | |
| `wall_material_id` | string or null | |
| `ceiling_material_id` | string or null | |
| `furniture` | list of Furniture | |

### `Wall`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `start`, `end` | point | Axis-aligned segment in metres. |
| `thickness_m` | number | |
| `kind` | enum | exterior or interior. |
| `room_ids` | list | Rooms on either side. Shared walls appear once. |
| `opening_ids` | list | Doors and windows placed on this wall. |

### `Door`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `wall_id` | string | Must refer to an existing wall. |
| `offset_m` | number | Distance from the wall start to the door centre. |
| `width_m`, `height_m` | number | |
| `swing` | enum | left, right, double, sliding. |
| `opens_into_room_id` | string or null | |

### `Window`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `wall_id` | string | Usually an exterior wall. |
| `offset_m` | number | Distance from the wall start to the window centre. |
| `width_m`, `height_m` | number | |
| `sill_height_m` | number | Height of the bottom edge above the floor. |

### `Stair`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `shape` | enum | straight or L-shaped. |
| `position` | point | Corner of the stair footprint. |
| `rotation_deg` | number | 0, 90, 180 or 270. |
| `width_m`, `run_m` | number | Footprint size. |
| `from_floor_id`, `to_floor_id` | string | Floors the stair connects. |
| `stair_room_ids` | list of string | One `staircase` room ID per connected floor (`[from_room_id, to_room_id]`). |
| `rise_m` | number | Total height climbed. |

### `Roof`

| Field | Type | Notes |
|-------|------|-------|
| `type` | enum | flat or gable. |
| `pitch_deg` | number | For gable roofs. |
| `overhang_m` | number | |
| `material_id` | string | |

### `Furniture`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `catalog_id` | string | Item in the furniture library (maps to a GLB file). |
| `room_id` | string | Owning room. |
| `position` | point | Centre in plan, metres. |
| `elevation_m` | number | Usually 0. |
| `rotation_deg` | number | 0, 90, 180 or 270. |
| `size_m` | object | Width, depth, height. |
| `material_overrides` | object or null | |

### `Material`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | |
| `name` | string | |
| `kind` | enum | wall, floor, ceiling, roof, furniture. |
| `colour` | string | Hex colour. |
| `texture` | string or null | Path under `assets/textures/`. |

### Lighting (inside `Room` or `Building.metadata`)

Each light has `id`, `type` (ceiling, lamp, spot), `position`, `intensity` and `colour`. Keep this simple in the first version.

---

## Rules the model must always satisfy

1. IDs are unique and never reused.
2. Every room polygon lies inside the buildable area of the plot.
3. Room polygons on the same floor do not overlap (touching edges are fine).
4. Every wall is axis-aligned, with positive length and thickness.
5. Every door and window refers to an existing wall, and fits inside the wall length (`offset_m` plus half the width stays within the wall).
6. Openings on the same wall do not overlap.
7. Every room has at least one door, and every room is reachable from the entrance.
8. Furniture lies inside its room and does not collide with other furniture or block doors.
9. Stairs connect two existing floors, reference one `staircase` room ID per connected floor in `stair_room_ids`, and the stair footprint lies inside its staircase room on both floors.
10. Derived values (area, wall lists, bounding boxes) are recomputed from the geometry, not edited by hand.

## Notes for fixtures

Hand-write at least three examples in `tests/fixtures/`:

- `1bhk_single_floor.json`
- `3bhk_single_floor.json`
- `two_storey_house.json`

Add several deliberately invalid files (overlapping rooms, door off wall, negative size) to test that validation rejects them.
