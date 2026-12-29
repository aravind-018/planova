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
