# Planova Architecture

## Overview

Planova is a modular monolith: one FastAPI backend with separated internal modules, and one React frontend. No microservices.

## Data flow

```
User text
   |
   v
[Local LLM]  (Ollama, small model)
   |   outputs
   v
Requirements JSON  --(Pydantic validation, retry on failure)-->
   |
   v
[Layout engine]  (Shapely + OR-Tools)
   |   outputs
   v
Building model  (shared JSON, single source of truth)
   |                    |
   v                    v
[2D editor]         [3D viewer]
(React + Konva)     (Three.js / R3F)
   |                    |
   +---- edits go through model-update functions ----+
```

Interior design reads and writes the same building model (furniture, materials, lighting).

## Hard rules

1. **Metres everywhere.** All stored dimensions and coordinates are in metres. Convert feet or other units only at the UI edge (input and display).
2. **One source of truth.** The building model is the only place architectural state lives. The 2D canvas and 3D scene are views. They never own data.
3. **All edits go through the model.** Every 2D or 3D interaction calls a model-update function, which validates the change, updates the model, and then both views re-render. Never mutate a Konva shape or Three.js mesh as the "real" change.
4. **The LLM never produces coordinates or geometry.** It only produces the requirements JSON (room types, counts, preferred sizes, adjacency wishes, floors, plot size). Layout is the engine's job.
5. **Validate at every boundary.** LLM output, layout engine output, editor changes and loaded files are all validated against the schema and geometry rules.
6. **Deterministic first.** Anything correctness-critical (geometry, collisions, validity) is deterministic code with tests. ML is only used for parsing and ranking.
7. **Stable IDs.** Every object has a unique ID that never changes, so 2D, 3D, undo/redo and saved versions refer to the same thing.

## Coordinate system

- Origin: bottom-left corner of the plot, at floor level of floor 0.
- x increases to the right (east), y increases upward in plan view (north).
- z is vertical (height), in metres. In Three.js, map plan (x, y) to scene (x, z) and height to scene y in one adapter function only.
- Rotation: degrees clockwise, 0, 90, 180 or 270.
- Wall thickness: default 0.23 m exterior, 0.115 m interior (configurable).
- Floor height default 3.0 m (configurable).

## Backend modules (`backend/planova/`)

| Package | Responsibility |
|---------|---------------|
| `schema/` | Pydantic models for requirements and building model. Single definition of the data. |
| `llm/` | Ollama client, prompts, requirement extraction, retry, follow-up questions. Mockable. |
| `layout/` | Plot, room sizing, placement (CP-SAT or subdivision), walls, openings, stairs, floors, alternatives. |
| `validation/` | Geometry validity checks shared by the engine and editor API. |
| `interior/` | Furniture catalogue, placement rules, clearances, suggestions. |
| `scoring/` | Optional layout scorer (scikit-learn). |
| `export/` | SVG, PDF, GLB helpers. |
| `storage/` | SQLite (later Postgres/Supabase), projects, versions. |
| `api/` | FastAPI routes. Thin, no business logic. |

## Frontend modules (`frontend/src/`)

| Folder | Responsibility |
|--------|---------------|
| `model/` | TypeScript types (generated from schema), Zustand store, model-update functions, undo/redo history. |
| `editor2d/` | Konva canvas, tools, snapping, measurements, properties panel. |
| `viewer3d/` | React Three Fiber scene, mesh builders, materials, cameras. |
| `interior/` | Furniture panel, placement tools, materials and lighting UI. |
| `requirements/` | Text input, follow-up questions, requirements review. |
| `api/` | Backend client. |
| `pages/` | Dashboard, project workspace. |

## Synchronization

- Phase 1: one-way. Model -> 2D and model -> 3D.
- Phase 2: edits in 2D (and later selected 3D edits like moving furniture) call model-update functions. The model emits a new state, and both views re-render from it.
- Each update is a small command object (type, target ID, payload) so undo/redo and versioning can reuse it.

## LLM component

- Runs locally through Ollama. Small model (1.5B-3B, quantized) because of 8 GB RAM.
- Output must match the requirements schema. Use constrained or JSON-mode output where available, then Pydantic validation, then up to N retries.
- If required fields are missing (plot size, number of bedrooms), return follow-up questions instead of guessing.
- During development, a mock LLM returns fixture JSON, so the rest of the system never depends on the model running.

## Layout engine outline

1. Read requirements and plot.
2. Expand into a room list with target areas and min/max dimensions.
3. Build an adjacency preference graph (kitchen-dining, bedroom-bathroom, and so on).
4. Place rooms (CP-SAT on a grid, or recursive subdivision with scoring) with no overlap and inside the plot.
5. Generate walls from room boundaries, merging shared walls.
6. Place doors and windows (doors on shared or circulation walls, windows on exterior walls).
7. Add stairs and assign floors if multi-storey.
8. Validate. Reject and retry invalid outputs.
9. Return several alternatives, optionally ranked by a scorer.

## Testing strategy

- Unit tests for every geometry function (pytest).
- Fixture buildings in `tests/fixtures/`.
- Requirement test set: 20-30 inputs with expected validity checks.
- Frontend tests for model-update functions and undo/redo (Vitest).
- Manual visual checks for 2D and 3D, with screenshots saved in `docs/`.
