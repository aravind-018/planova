# Planova — Chronological Development History (`till_now.md`)

This file is the permanent, append-only chronological record of Planova's development. Every meaningful operation, implementation, fix, test addition, dependency change, architectural decision, and Git integration must be appended as a new dated entry at the end without modifying or removing prior entries.

---

## Historical Summary (Initial Commit through Step 3A-2a)

### 2026-12-23 — Project Scaffold, Specs & Core Backend Foundations

- **Initial setup (`c6b715a`, `20c2f04`, `55abd74`):** Added `LICENSE`, `.gitignore`, `README.md`, `PROJECT.md`, `ARCHITECTURE.md`, `CONVENTIONS.md`, and `SCHEMA.md` establishing core principles (metres everywhere, single source of truth, deterministic geometry first, frozen `schema/` contracts).
- **Schema models & fixtures (`2d29502`, branch `feat/schema-models`):** Implemented Pydantic v2 models in `backend/planova/schema/` (`common.py`, `requirements.py`, `building.py`), `pyproject.toml`, `requirements.txt`, 3 valid fixtures (`1bhk_single_floor.json`, `3bhk_single_floor.json`, `two_storey_house.json`), 4 invalid fixtures, and `tests/backend/test_schema.py`.
- **Validation engine (`859f12a`, merged `8cfef61`, branch `feat/validation`):** Implemented `backend/planova/validation/` (`models.py`, `geometry.py`, `rules.py`) with 23 `IssueCode` values, Shapely geometry helpers, and `tests/backend/test_validation.py`.
- **Validation consistency refactor (`c79e75c`, `70ac7af`, merged `3ed37cf`, branch `feat/validation-consistency`):** Unified schema and report validation into `backend/planova/validation/invariants.py` with `fail_fast` parity and isolated warning semantics.
- **Step 3A-1a — Layout geometry primitives (`02ff0dd`, `3984b5e`, merged `96fe650`, branch `feat/layout-geometry`):** Implemented `backend/planova/layout/geometry.py` (unit conversions, exact `Decimal` `ROUND_HALF_EVEN` grid utilities, rectangle/polygon helpers, splitting, shared-edge extraction) and `tests/backend/test_layout_geometry.py`.
- **Step 3A-1b — Atomic wall extraction (`16e2c5c`, merged `8079534`, branch `feat/layout-walls`):** Implemented `backend/planova/layout/walls.py` (`extract_atomic_walls`, `normalize_segment`, `WallTopologyError`) with tolerance-based clustering and drift rejection, plus `tests/backend/test_layout_walls.py`.
- **Step 3A-1c — Door & window placement (`9adc189`, branch `feat/layout-openings`):** Implemented `backend/planova/layout/openings.py` (`available_wall_intervals`, `place_door_on_wall`, `place_window_on_wall`, `attach_opening_to_wall`) and `tests/backend/test_layout_openings.py`.

### 2026-12-28 — Merges & Step 3A-1d (Staircase Positioning)

- **Merged & pushed `feat/layout-openings`:** Merge commit `c27bb5d556a972d5146f45fa9df72bbca192d766` pushed to `origin/main` (127 backend tests passing).
- **Step 3A-1d — Staircase positioning (`c10cc3112d78a47223be76fe3c44ca8ba2e6f73a`, branch `feat/layout-stairs`):**
  - Read-only technical design inspection completed first.
  - Implemented `backend/planova/layout/stairs.py` (`DEFAULT_STAIR_MARGIN_M`, `stair_footprint_rect`, `stair_anchor_bounds`, `validate_stair_placement`, `place_stair_between_floors`, `attach_stair_to_floor`), re-exported from `planova.layout`, and added `tests/backend/test_layout_stairs.py` (44 new tests).
  - Documented schema limits: `STRAIGHT` exact box, `L_SHAPED` bounding envelope only, `u_shaped` rejected, `180`/`270` metadata preserved without climb direction semantics.
  - Independent read-only code review verdict: **APPROVE** (3 Low findings, 1 Info note, no blocking defects).
  - Pushed `feat/layout-stairs` to `origin/feat/layout-stairs` and merged into local `main` via `--no-ff` at `f7e31dab401088e4494305c5d9d64dee245607f6` (171 backend tests passing; 7 fresh-process imports OK). Local `main` remains unpushed pending approval.

### 2026-12-29 — Step 3A-2a (Room Models & Layout Constraints)

- **Branch & commit:** `feat/layout-room-models` at `1897dbc4f438e0f28b8ef3835a51bd8e49532ef9` (branched from local `main` `f7e31dab`, pushed to `origin/feat/layout-room-models`; not yet merged into `main`).
- **Files created/modified:** `backend/planova/layout/models.py`, `backend/planova/layout/constraints.py`, `backend/planova/layout/__init__.py`, `tests/backend/test_layout_models.py`.
- **Key deliverables:**
  - Solver-agnostic room specification and placement models (`RoomZone`, `DimensionRange`, `AreaRange`, `RoomDefaults`, `DEFAULT_ROOM_PROFILES`, `ROOM_SUBTYPE_ALIASES`, `default_profile_for`, `RoomSpec`, `PlacedRoom`, `FloorLayoutSpec`, `FloorLayout`, `expand_requirements_to_room_specs`) keeping frozen `planova.schema` untouched.
  - Hard/soft constraint models and deterministic evaluators (`ConstraintPriority`, `ConstraintKind`, `AdjacencyConstraint`, `SeparationConstraint`, `FloorRestrictionConstraint`, `DirectionPreferenceConstraint`, `ExteriorWallConstraint`, `ConnectivityConstraint`, `LayoutConstraintSet`, `ConstraintViolation`, `LayoutEvaluation`, `check_layout_invariants`, `evaluate_floor_layout`, `evaluate_building_layout`, `build_constraints_from_requirements`).
  - Verification: 195 backend tests passed (`pytest -p no:cacheprovider -q`, 0.84s), 9 fresh-process imports OK, `git diff --check` clean.
- **Corrections noted during implementation:** Fixed `default_profile_for()` to raise `ValueError` instead of `KeyError` on unsupported room types; fixed `expand_requirements_to_room_specs()` to scale dimension bounds against `target_m2`; updated `two_storey_house.json` integration test to assert both default-profile rejection of oversized `4×5 m` bathrooms and zero-violation pass with matching specs.

---

## 2026-12-29 — Step 3A-2b: Deterministic Single-Floor Room Placement

- **Date:** 2026-12-29
- **Development phase and task:** Step 3A-2b — Deterministic Single-Floor Room Placement Engine (plus push of `feat/layout-room-models` and creation of `till_now.md`).
- **Objective:**
  - Prepare and push `feat/layout-room-models` (`1897dbc4`) to `origin` without merging or pushing `main`.
  - Establish permanent chronological development logging in `till_now.md`.
  - Implement a deterministic, constraint-guided single-floor room placement engine integrating with Step 3A-2a models/constraints, `layout/geometry.py`, `layout/walls.py`, `layout/openings.py`, and `validation/`.
- **Architecture and design decisions:**
  - Kept `planova.schema` and `planova.validation` untouched (zero new dependencies).
  - Placed the engine in a dedicated module `backend/planova/layout/placement.py` with clean separation across input validation, preflight checks, guillotine bipartition generation, per-cell fitting, `evaluate_floor_layout()` checking, deterministic scoring, bounded backtracking, and structured `PlacementResult` construction.
  - Selected **Constraint-Guided Guillotine Binary Subdivision with Deterministic Backtracking** over purely greedy placement or random search because Planova's rooms are axis-aligned rectangles, guillotine splits guarantee zero overlap and containment by construction, and clean shared edges feed directly into `extract_atomic_walls()`.
  - Supported two deterministic fitting strategies inside each allocated cell: `"fill"` (maximizes shared walls) and `"target"` (shrinks toward `target_m2` / minimum feasible size, leaving explicit `residual_area_m2` and allowing `SeparationConstraint(min_distance_m > 0)` gaps using opposite-corner cell anchoring).
  - Branched `feat/layout-room-placement` from `feat/layout-room-models` (`1897dbc4`) because Step 3A-2a is not yet merged into `main`. Merge order when approved must be: `feat/layout-room-models` into `main` first (`--no-ff`), then `feat/layout-room-placement` into `main` (`--no-ff`).
- **Files created, modified or deleted:**
  - Created: `backend/planova/layout/placement.py`
  - Created: `tests/backend/test_layout_placement.py`
  - Created: `till_now.md`
  - Modified: `backend/planova/layout/__init__.py` (re-exports only)
  - Deleted: none
- **Features and interfaces implemented:**
  - `DEFAULT_MAX_CANDIDATES = 256`
  - `PlacementFailureReason` enum (`EMPTY_ROOMS`, `TOTAL_MIN_AREA_EXCEEDS_BOUNDARY`, `ROOM_EXCEEDS_BOUNDARY`, `FLOOR_RESTRICTION_VIOLATION`, `CONTRADICTORY_CONSTRAINTS`, `HARD_CONSTRAINT_VIOLATION`, `SEARCH_LIMIT_EXCEEDED`)
  - `PlacementResult` model (`success`, `floor_layout`, `evaluation`, `failure_reasons`, `messages`, `score`, `residual_area_m2`, `candidates_evaluated`, `search_truncated`)
  - `place_single_floor_rooms(boundary, room_specs, constraint_set, *, floor_level=0, floor_id=None, grid_m=DEFAULT_GRID_M, max_candidates=256, eps=DEFAULT_EPS) -> PlacementResult`
- **Important algorithms and their behaviour:**
  - **Preflight checks:** Rejects empty room lists, total minimum effective area exceeding boundary area, rooms unable to fit in either `0°` or `90°`, hard floor-level mismatches, impossible hard adjacency edge lengths, and contradictory hard adjacency/separation pairs before starting search.
  - **Canonical orderings:** Builds deterministic room orderings: area-descending (`(-target_area, id)`), hard-adjacency-grouped BFS ordering (when hard adjacencies exist), and ID-sorted ordering.
  - **Recursive bipartition:** Splits perpendicular to the longer side first, evaluates all split indices `1..n-1`, proposes proportional, midpoint/center-clamped, `lo`, and `hi` cuts snapped via existing `split_rect_vertical()` / `split_rect_horizontal()` (skipping boundary-collapsing cuts cleanly). Swaps halves for `n <= 4` to satisfy direction preferences and separation layouts.
  - **Per-cell fitting:** Tries `rotation_deg = 0` then `90`, enforces `area.min_m2`/`max_m2`, `width`/`length` bounds, and `max_aspect_ratio`, anchors by `preferred_direction` or corner bias, and never mutates inputs.
  - **Deterministic scoring:** Ranks feasible candidates strictly by `(total_penalty, target_area_error, residual_area_m2, canonical_bounds_signature)`.
  - **Failure handling:** Never relaxes hard constraints and never returns an invalid `FloorLayout`. Invalid caller arguments raise `ValueError`; geometric/constraint infeasibility returns `PlacementResult(success=False, floor_layout=None, ...)` with machine-readable reasons, diagnostic `evaluation` from the closest infeasible candidate, and `search_truncated` when `max_candidates` is reached.
- **Constraints and invariants:**
  - Reuses `evaluate_floor_layout()` and `check_layout_invariants()` as the single source of truth for containment, non-overlap, area/dimension/aspect-ratio bounds, floor restrictions, adjacency, separation, exterior walls, direction preferences, and shared-edge connectivity.
  - Removed one unused helper (`_group_min_extent`) during implementation cleanup before running tests.
- **Tests added:**
  - `tests/backend/test_layout_placement.py` (13 tests): exact single-room placement, oversized boundary residual space, 4-room varied-dimension placement, area/dimension bounds enforcement, `90°` rotation fit for non-square boundary, required hard adjacency (3-room living/kitchen/bedroom with `min_shared_edge_m=1.0`), required hard separation creating a gap, infeasible empty/total-area/room-exceeds-boundary, infeasible floor restriction & impossible adjacency edge length, contradictory separation + connectivity, invalid caller arguments raising `ValueError`, order-independent deterministic output, `max_candidates=1` truncation reporting, and end-to-end integration (`place_single_floor_rooms` -> `extract_atomic_walls` -> `place_door_on_wall` -> `attach_opening_to_wall` -> `Building` -> `validate_building()` with 0 errors and 0 warnings).
- **Full test-suite results:**
  - `pytest -p no:cacheprovider -q`: **208 passed in 1.59s** (exit code `0`) — 195 existing + 13 new tests.
- **Import and diff-check results:**
  - Fresh-process imports: all 10 OK (`planova.layout`, `planova.layout.geometry`, `planova.layout.walls`, `planova.layout.openings`, `planova.layout.stairs`, `planova.layout.models`, `planova.layout.constraints`, `planova.layout.placement`, `planova.schema`, `planova.validation`).
  - `git diff --check`: exit code `0`.
- **Git branch and commit information:**
  - Pushed `feat/layout-room-models` (`1897dbc4f438e0f28b8ef3835a51bd8e49532ef9`) to `origin/feat/layout-room-models` (no force-push).
  - Current branch: `feat/layout-room-placement` (branched from `feat/layout-room-models`).
  - Local `main` remains at `f7e31dab401088e4494305c5d9d64dee245607f6` (not merged, not pushed).
  - Commit created locally in this task (`feat: implement deterministic single-floor room placement`, hash recorded in final report / `git log -1`).
- **Known limitations and unresolved issues:**
  - Single-floor only; multi-floor orchestration and staircase-room vertical alignment are not yet implemented.
  - Guillotine subdivision cannot express pinwheel (non-guillotine) 5-room packings.
  - Bounded search (`DEFAULT_MAX_CANDIDATES = 256`) may report `SEARCH_LIMIT_EXCEEDED` on larger room counts (`n >= 6`) with tight hard constraints.
  - Door-based reachability (vs. shared-edge adjacency) and automatic window/door generation orchestration belong in subsequent steps.
  - `grid_m=0.05` snapping can skip exact non-grid-aligned tight fits unless callers pass `grid_m=None`.
  - No ML/GNN or OR-Tools CP-SAT solver is implemented yet.
- **Next recommended development step:**
  - Review and merge `feat/layout-room-models` into `main` (`--no-ff`), then review and merge `feat/layout-room-placement` into `main` (`--no-ff`), then begin **Step 3A-2c — Multi-Floor Layout Orchestration & Staircase Room Alignment** (plus optional CP-SAT alternative solver once `ortools` dependency approval is requested).


---

## 2026-12-29 — Step 3A-2c: Multi-Floor Layout Orchestration and Staircase Alignment

- **Date:** 2026-12-29
- **Development phase and task:** Step 3A-2c — Multi-Floor Layout Orchestration and Staircase Alignment (plus push of `feat/layout-room-placement` and `--no-ff` merges of Steps 3A-2a and 3A-2b into local `main`).
- **Objective:**
  - Integrate `feat/layout-room-models` (`1897dbc4`) and `feat/layout-room-placement` (`9deeafea`) into local `main` in required order without pushing `main`.
  - Build a deterministic multi-floor orchestration pipeline that coordinates floor layout generation, vertical staircase core alignment, stair placement/validation, atomic wall extraction, door/window placement, `Building` assembly, and full `validate_building()` checking.
- **Git preparation completed:**
  - Pushed `feat/layout-room-placement` (`9deeafeaed5440c624ff43a39ac2abdcca62d66b`) to `origin/feat/layout-room-placement` (no force-push).
  - Merged `feat/layout-room-models` into local `main` (`--no-ff`, merge commit `460bf38`).
  - Merged `feat/layout-room-placement` into local `main` (`--no-ff`, merge commit `7ffc514`).
  - Branched `feat/layout-multifloor` from local `main` (`7ffc514`). Local `main` remains unpushed pending explicit approval.
- **Architecture and design decisions:**
  - Preserved frozen `planova.schema` and `planova.validation` unchanged; added zero new dependencies.
  - Added `backend/planova/layout/multifloor.py` reusing `place_single_floor_rooms()`, `place_stair_between_floors()`, `validate_stair_placement()`, `attach_stair_to_floor()`, `extract_atomic_walls()`, `place_door_on_wall()`, `place_window_on_wall()`, `attach_opening_to_wall()`, `door_clearance_rect()`, and `validate_building()`.
  - **Staircase core alignment:** Groups connected `(level, room_id)` stair specs into chains (union-find), computes a shared `(core_w, core_h)` inside the common boundary of all chain levels, and tests deterministic edge/corner reservations (`west`, `east`, `south`, `north`, `west_full`, `east_full`) so remaining rooms are placed via `place_single_floor_rooms()` without relaxing hard constraints.
  - Pre-placed `existing_layout` floors are never silently moved; misaligned staircase rooms fail explicitly with `STAIR_ALIGNMENT_FAILED`.
  - **Floor footprint handling:** Uses `boundary` when rooms tightly fill the boundary, or `shapely.ops.unary_union` when valid single polygon with residual pockets.
  - **Opening orchestration:** Places one exterior entrance door on floor 0 (preferring `living`/`hall`/`dining`), then places interior doors along a deterministic BFS spanning tree rooted at the entrance (floor 0) or staircase room (upper floors) for guaranteed reachability. Tracks `door_clearance_ok` against stair footprints. Places optional centered exterior windows on daylight rooms (`living`, `bedroom`, `kitchen`, `study`, `dining`).
- **Files created, modified or deleted:**
  - Created: `backend/planova/layout/multifloor.py`
  - Created: `tests/backend/test_layout_multifloor.py`
  - Modified: `backend/planova/layout/__init__.py` (re-exports only)
  - Modified: `till_now.md` (appended this entry; all prior entries preserved verbatim)
  - Deleted: none
- **Features and interfaces implemented:**
  - `MultiFloorFailureReason` (12 machine-readable failure codes)
  - `FloorPlanRequest`, `StairConnectionSpec`, `MultiFloorBuildingRequest`
  - `StairAlignmentInfo`, `MultiFloorResult`
  - `generate_multifloor_building(request, *, eps=DEFAULT_EPS) -> MultiFloorResult`
- **Important algorithms and their behaviour:**
  - **Chain grouping:** Union-find links consecutive staircase rooms (e.g., `st_0 -> st_1 -> st_2` on a 3-storey building) into one aligned vertical core.
  - **Two-pass strip allocation:** Supports both full-strip core reservation and corner-core + pocket-room filling so staircase rooms obey `max_length`/`max_aspect_ratio` while keeping rectangular footprints.
  - **Stair placement:** Stored once on `from_floor.stairs`; `rise_m = to_elev - from_elev` strictly enforced with zero `STAIR_RISE_MISMATCH` warnings.
  - **Bug fixed during test run:** `_next_id()` inside `_populate_floor_openings()` originally inserted candidate opening IDs into `reserved_ids` *before* calling `place_door_on_wall()`/`place_window_on_wall()`, causing self-collision `ValueError`s. Fixed to register IDs only after successful placement. Also removed an unused placeholder block (`buildable_poly`) in `_validate_request_basics()`.
- **Constraints and invariants:**
  - Enforces ascending unique floor levels starting at `0`, strictly increasing elevations, global entity ID uniqueness, floor boundaries inside `plot.buildable_area`, staircase room types and alignment, consecutive stair connections (when `require_consecutive_stairs=True`), hard floor constraints, and full `Building` + `validate_building()` validity.
- **Tests added:**
  - `tests/backend/test_layout_multifloor.py` (7 comprehensive tests): 2-floor generated building with full validation & JSON round-trip, 3-floor generated building with varied elevations (`0.0 -> 3.2 -> 6.1`) & 3-level aligned core, missing stair / empty floors / non-increasing elevations / invalid floor order, duplicate room IDs across floors & floor boundary violation, non-staircase room stair reference & misaligned pre-placed staircase rooms, full orchestration of `two_storey_house.json` room layouts (`0 errors, 0 warnings`), and deterministic repeated generation.
- **Full test-suite results:**
  - `pytest -p no:cacheprovider -q`: **215 passed in 1.72s** (exit code `0`) — 208 existing + 7 new multi-floor tests.
- **Import and diff-check results:**
  - Fresh-process imports: all 11 OK (`planova.layout`, `geometry`, `walls`, `openings`, `stairs`, `models`, `constraints`, `placement`, `multifloor`, `schema`, `validation`).
  - `git diff --check`: exit code `0`.
- **Git branch and commit information:**
  - Branch: `feat/layout-multifloor` (branched from local `main` `7ffc514`).
  - Local commit created with implementation, tests, and `till_now.md` update (`feat: implement multi-floor layout orchestration`). Not pushed, not merged into `main`.
  - Local `main` (`7ffc514`) remains ahead of `origin/main` (`c27bb5d`) and unpushed pending explicit approval.
- **Known limitations and unresolved issues:**
  - Auto-reservation currently supports one vertical staircase chain per generated building (multiple independent chains require `existing_layout` floors).
  - Door-clearance conflict against stair footprints is reported (`StairAlignmentInfo.door_clearance_ok`) rather than re-routing the door or shifting the stair.
  - `StairShape.L_SHAPED` remains envelope-only; U-shaped stairs remain unsupported.
  - Single-floor pocket/strip strategy uses greedy room selection for the pocket sub-rect, which may not find solutions for tightly coupled multi-room cross-strip adjacencies.
  - No OR-Tools CP-SAT solver, GNN integration, FastAPI endpoints, or frontend editor yet.
- **Next recommended development step:**
  - Review and merge `feat/layout-multifloor` into `main` (`--no-ff`) and push `main` once approved; then proceed to **Step 3B — End-to-End Requirements-to-Building Pipeline & Mock LLM / API Layer** (or optional CP-SAT layout solver backend behind the same `LayoutConstraintSet` interface).


---

## 2026-12-29 — Step 3B: End-to-End Requirements-to-Building Generation Pipeline

- **Date:** 2026-12-29
- **Development phase and task:** Step 3B — End-to-End Requirements-to-Building Generation Pipeline & Mock Requirement Interpreter (plus push and `--no-ff` merge of `feat/layout-multifloor` into local `main`).
- **Objective:**
  - Push `feat/layout-multifloor` (`93fe3129`), merge into local `main` via `--no-ff` (without pushing `main`), verify tests/imports/diff-check on `main`, and branch `feat/requirements-pipeline`.
  - Implement a pluggable mock requirement interpreter (`planova.llm`) strictly separated from geometry generation, ready for future Gemini/Ollama API integration.
  - Implement a unified staged requirements-to-building pipeline (`planova.layout.pipeline`) coordinating existing single-floor placement, multi-floor orchestration, wall/opening extraction, and full `validate_building()` validation.
- **Git preparation completed:**
  - Pushed `feat/layout-multifloor` (`93fe31295259f9923620b3011ed392365a369e16`) to `origin/feat/layout-multifloor` (no force-push).
  - Merged `feat/layout-multifloor` into local `main` (`--no-ff`, merge commit `b045fbdac44ea04b0660f2ca88f356d1d21fd19b`); verified 215 backend tests, imports, and `git diff --check` on `main`.
  - Branched `feat/requirements-pipeline` from local `main` (`b045fbd`). Local `main` remains unpushed pending explicit approval.
- **Architecture and design decisions:**
  - Preserved frozen `planova.schema` and `planova.validation` untouched; added zero new dependencies.
  - Created `backend/planova/llm/` with a `@runtime_checkable` `RequirementInterpreter` protocol and deterministic `MockRequirementInterpreter` returning `planova.schema.requirements.Requirements` only — never geometric coordinates, polygons, walls, or doors. Missing plot dimensions or room requests return `follow_up_questions` instead of guessing.
  - Created `backend/planova/layout/pipeline.py` reusing `expand_requirements_to_room_specs()`, `place_single_floor_rooms()`, `generate_multifloor_building()`, `extract_atomic_walls()`, `_compute_floor_footprint()`, `_populate_floor_openings()`, and `validate_building()`.
  - **Circular import prevented:** `planova.llm.interpreter` imports `ft_to_m` from `planova.layout.geometry`; moving `MockRequirementInterpreter` import in `planova.layout.pipeline` inside `generate_building_from_text()` (`TYPE_CHECKING` at module level) keeps import order completely acyclic whether importing `planova.llm` or `planova.layout` first.
  - **JSON round-trip compatibility:** Added a `before` model validator on `PipelineResult` stripping `ValidationReport`'s computed fields (`is_valid`, `errors`, `warnings`) so `PipelineResult.model_validate_json()` succeeds without modifying frozen `validation/models.py`.
- **Files created, modified or deleted:**
  - Created: `backend/planova/llm/__init__.py`
  - Created: `backend/planova/llm/interpreter.py`
  - Created: `backend/planova/layout/pipeline.py`
  - Created: `tests/backend/test_requirements_pipeline.py`
  - Modified: `backend/planova/layout/__init__.py` (re-exports only)
  - Modified: `till_now.md` (appended this entry; all prior entries preserved verbatim)
  - Deleted: none
- **Features and interfaces implemented:**
  - `planova.llm`: `InterpretationResult`, `RequirementInterpreter`, `MockRequirementInterpreter`.
  - `planova.layout.pipeline`: `PIPELINE_VERSION`, `PipelineFailureReason` (11 codes), `SeparationPreference`, `PipelineOptions`, `GenerationMetadata`, `PipelineResult`, `generate_building_from_requirements()`, `generate_building_from_text()`.
- **Important algorithms and pipeline stages:**
  - **Stage A (Input processing):** Accepts `Requirements` + optional `PipelineOptions` (setbacks, floor height, stair sizing/shape, `SeparationPreference`, grid step, candidate cap).
  - **Stage B (Normalization):** Validates mandatory plot dimensions, setbacks/buildable area, non-empty rooms, finite preferred areas, and floor assignment bounds (`0 <= floor < floors`). Deterministically distributes unassigned rooms (public/service rooms to floor 0, private rooms to upper floor when multi-floor) and auto-adds staircase rooms if missing on multi-floor requests (emitting explicit warnings).
  - **Stage C (Constraint generation):** Expands specs via `expand_requirements_to_room_specs()`, builds per-floor `LayoutConstraintSet`, `FloorPlanRequest`, and consecutive `StairConnectionSpec`s.
  - **Stage D (Layout generation):** Calls `place_single_floor_rooms()` directly for single-floor requests (`floors == 1`) and `generate_multifloor_building()` for multi-floor requests (`floors > 1`).
  - **Stage E (Validation):** Runs `validate_building()` on every assembled `Building`; never returns `success=True` for an invalid building.
  - **Stage F (Result):** Returns JSON-serializable `PipelineResult` with `building`, `floor_layouts`, `validation_report`, `failure_reasons`, `errors`, `warnings`, `follow_up_questions`, and `metadata`.
- **Corrections noted during verification:**
  - First test/import run caught (1) a circular import when importing `planova.llm` before `planova.layout` and (2) `ValidationReport`'s computed fields failing `extra="forbid"` during `PipelineResult.model_validate_json()`. Both were fixed cleanly in `pipeline.py` (lazy runtime interpreter import + `before` validator stripping derived `validation_report` fields).
- **Tests added:**
  - `tests/backend/test_requirements_pipeline.py` (11 tests): mock interpreter protocol & feet-to-metres parsing with adjacency, follow-up questions on empty/missing-plot/missing-rooms prompts, valid single-floor generation with full `PipelineResult` JSON round-trip, valid multi-floor generation with auto-added stairs & zero validation errors, end-to-end text-to-building generation, incomplete text follow-ups, custom interpreter injection, missing plot / empty rooms / invalid floor assignment failures, infeasible layout & contradictory hard adjacency/separation failures, deterministic repeated generation, invalid setbacks & invalid `eps` handling.
- **Full test-suite results:**
  - `pytest -p no:cacheprovider -q`: **226 passed in 2.47s** (exit code `0`) — 215 existing + 11 new tests.
- **Import and diff-check results:**
  - Fresh-process imports: all 14 OK (`planova.llm`, `planova.llm.interpreter`, `planova.layout`, `geometry`, `walls`, `openings`, `stairs`, `models`, `constraints`, `placement`, `multifloor`, `pipeline`, `planova.schema`, `planova.validation`).
  - `git diff --check`: exit code `0`.
- **Git branch and commit information:**
  - Branch: `feat/requirements-pipeline` (branched from local `main` `b045fbd`).
  - Local commit created with implementation, tests, and `till_now.md` update (`feat: implement end-to-end requirements generation pipeline`). Not pushed, not merged into `main`.
  - Local `main` (`b045fbd`) remains ahead of `origin/main` (`c27bb5d`) and unpushed pending explicit approval.
- **Known limitations and unresolved issues:**
  - `MockRequirementInterpreter` is regex-based and covers common phrasing only; real Gemini/Ollama API integration is planned for a later step.
  - Multi-floor room distribution heuristic assigns rooms deterministically without optimizing thermal/plumbing/structural stacking (other than staircase rooms).
  - Auto-added staircase rooms use default sizing (`1.2 x 3.0 m` straight envelope); these are generation defaults, not building-code standards.
  - No FastAPI HTTP endpoints, SQLite persistence, OR-Tools CP-SAT backend, GNN scorer, or frontend UI yet.
- **Next recommended development step:**
  - Review and merge `feat/requirements-pipeline` into `main` (`--no-ff`) and push `main` once approved; then proceed to **Step 4 — FastAPI Backend API & Storage Layer** (exposing `/generate`, `/validate`, project save/load endpoints over the existing pipeline) or real Gemini/Ollama interpreter integration.
