"""End-to-end requirements-to-building generation pipeline for Planova.

Coordinates existing Planova modules without duplicating geometry, wall,
opening, stair, or validation logic:

- Stage A: Input processing (``planova.schema.requirements.Requirements`` + options).
- Stage B: Requirement normalization (plot/setbacks, floor distribution, stair checks).
- Stage C: Constraint generation (``RoomSpec``, ``LayoutConstraintSet``,
  ``FloorPlanRequest``, ``StairConnectionSpec``).
- Stage D: Layout generation:
    - Single-floor -> ``place_single_floor_rooms()`` + ``extract_atomic_walls()``
      + ``_populate_floor_openings()``.
    - Multi-floor -> ``generate_multifloor_building()``.
- Stage E: Full validation via ``validate_building()``.
- Stage F: JSON-serializable ``PipelineResult`` with metadata, errors, warnings.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import Field, field_validator, model_validator

from planova.layout.constraints import (
    AdjacencyConstraint,
    ConnectivityConstraint,
    ConstraintPriority,
    DirectionPreferenceConstraint,
    ExteriorWallConstraint,
    FloorRestrictionConstraint,
    LayoutConstraintSet,
    SeparationConstraint,
)
from planova.layout.geometry import DEFAULT_GRID_M
from planova.layout.models import (
    FloorLayout,
    FloorLayoutSpec,
    RoomSpec,
    _reject_bool_int,
    _reject_bool_non_finite,
    _require_non_blank,
    expand_requirements_to_room_specs,
)
from planova.layout.multifloor import (
    FloorPlanRequest,
    MultiFloorBuildingRequest,
    StairConnectionSpec,
    _compute_floor_footprint,
    _populate_floor_openings,
    generate_multifloor_building,
)
from planova.layout.placement import DEFAULT_MAX_CANDIDATES, place_single_floor_rooms
from planova.layout.walls import WallTopologyError, extract_atomic_walls
from planova.schema.building import Building, Floor, Plot
from planova.schema.common import PlanovaModel, RoomType, Setbacks, StairShape
from planova.schema.requirements import Requirements
from planova.validation.geometry import DEFAULT_EPS
from planova.validation.models import ValidationReport
from planova.validation.rules import validate_building

if TYPE_CHECKING:
    from planova.llm.interpreter import RequirementInterpreter

PIPELINE_VERSION: str = "0.1.0"

_GROUND_PREFERRED_TYPES: frozenset[RoomType] = frozenset(
    {
        RoomType.LIVING,
        RoomType.KITCHEN,
        RoomType.DINING,
        RoomType.HALL,
        RoomType.POOJA,
        RoomType.UTILITY,
        RoomType.GARAGE,
        RoomType.STORE,
    }
)
_DEFAULT_STAIR_WIDTH_M: float = 1.2
_DEFAULT_STAIR_RUN_M: float = 3.0


class PipelineFailureReason(str, Enum):
    """Machine-readable reason for end-to-end pipeline failure."""

    MISSING_PLOT_SIZE = "missing_plot_size"
    EMPTY_ROOMS = "empty_rooms"
    INVALID_REQUIREMENTS = "invalid_requirements"
    INVALID_FLOOR_ASSIGNMENT = "invalid_floor_assignment"
    CONSTRAINT_ERROR = "constraint_error"
    LAYOUT_INFEASIBLE = "layout_infeasible"
    MULTIFLOOR_FAILED = "multifloor_failed"
    WALL_EXTRACTION_FAILED = "wall_extraction_failed"
    OPENING_PLACEMENT_FAILED = "opening_placement_failed"
    VALIDATION_FAILED = "validation_failed"
    INTERPRETATION_INCOMPLETE = "interpretation_incomplete"


class SeparationPreference(PlanovaModel):
    """Optional caller-supplied separation preference between two room types."""

    room_a: RoomType
    room_b: RoomType
    min_distance_m: float = Field(default=0.0, ge=0)
    required: bool = False

    @field_validator("min_distance_m", mode="before")
    @classmethod
    def _validate_dist(cls, value: Any) -> Any:
        return _reject_bool_non_finite(value, "min_distance_m")

    @model_validator(mode="after")
    def _validate_distinct(self) -> SeparationPreference:
        if self.room_a == self.room_b:
            raise ValueError(
                f"SeparationPreference must reference two distinct types, got {self.room_a!r}."
            )
        return self


class PipelineOptions(PlanovaModel):
    """Optional generation parameters applied outside frozen ``Requirements``."""

    building_id: str = Field(default="bld_pipeline", min_length=1)
    name: str = Field(default="Planova Generated House", min_length=1)
    setbacks_m: Setbacks = Field(default_factory=Setbacks)
    floor_height_m: float = Field(default=3.0, gt=0)
    auto_doors: bool = True
    auto_windows: bool = True
    stair_width_m: float = Field(default=_DEFAULT_STAIR_WIDTH_M, gt=0)
    stair_run_m: float = Field(default=_DEFAULT_STAIR_RUN_M, gt=0)
    stair_shape: StairShape = StairShape.STRAIGHT
    separations: list[SeparationPreference] = Field(default_factory=list)
    grid_m: float | None = DEFAULT_GRID_M
    max_candidates_per_floor: int = Field(default=DEFAULT_MAX_CANDIDATES, ge=1)
    require_connectivity: bool = True

    @field_validator("building_id", "name")
    @classmethod
    def _validate_text(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("floor_height_m", "stair_width_m", "stair_run_m", mode="before")
    @classmethod
    def _validate_dims(cls, value: Any, info: Any) -> Any:
        return _reject_bool_non_finite(value, info.field_name)

    @field_validator("grid_m", mode="before")
    @classmethod
    def _validate_grid(cls, value: Any) -> Any:
        if value is None:
            return None
        val = _reject_bool_non_finite(value, "grid_m")
        if val <= 0.0:
            raise ValueError(f"grid_m must be positive, got {value!r}.")
        return val

    @field_validator("max_candidates_per_floor", mode="before")
    @classmethod
    def _validate_max_cand(cls, value: Any) -> Any:
        return _reject_bool_int(value, "max_candidates_per_floor")


class GenerationMetadata(PlanovaModel):
    """Serializable summary metadata for a pipeline execution."""

    pipeline_version: str = PIPELINE_VERSION
    generator: str = "planova.layout.pipeline"
    strategy: str
    floors_requested: int = Field(ge=0)
    rooms_requested: int = Field(ge=0)
    rooms_placed: int = Field(ge=0)
    stairs_placed: int = Field(ge=0)
    grid_m: float | None = None
    interpreter_name: str | None = None


class PipelineResult(PlanovaModel):
    """Serializable structured result of the requirements-to-building pipeline."""

    success: bool
    building: Building | None = None
    floor_layouts: dict[int, FloorLayout] = Field(default_factory=dict)
    validation_report: ValidationReport | None = None
    failure_reasons: tuple[PipelineFailureReason, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    follow_up_questions: tuple[str, ...] = ()
    metadata: GenerationMetadata | None = None

    @model_validator(mode="before")
    @classmethod
    def _strip_validation_report_computed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("validation_report"), dict):
            vr = data["validation_report"]
            derived = ("is_valid", "errors", "warnings")
            if any(k in vr for k in derived):
                return {
                    **data,
                    "validation_report": {k: v for k, v in vr.items() if k not in derived},
                }
        return data


def _fail_pipeline(
    reasons: list[PipelineFailureReason],
    errors: list[str],
    *,
    warnings: list[str] | None = None,
    follow_up_questions: list[str] | None = None,
    floor_layouts: dict[int, FloorLayout] | None = None,
    validation_report: ValidationReport | None = None,
    metadata: GenerationMetadata | None = None,
) -> PipelineResult:
    return PipelineResult(
        success=False,
        building=None,
        floor_layouts={} if floor_layouts is None else floor_layouts,
        validation_report=validation_report,
        failure_reasons=tuple(dict.fromkeys(reasons)),
        errors=tuple(dict.fromkeys(errors)),
        warnings=() if warnings is None else tuple(dict.fromkeys(warnings)),
        follow_up_questions=(
            () if follow_up_questions is None else tuple(dict.fromkeys(follow_up_questions))
        ),
        metadata=metadata,
    )


def _normalize_and_validate_requirements(
    requirements: Requirements,
    options: PipelineOptions,
    tol: float,
) -> tuple[Plot | None, list[PipelineFailureReason], list[str], list[str]]:
    reasons: list[PipelineFailureReason] = []
    errors: list[str] = []
    warnings: list[str] = []

    pw = requirements.plot.width_m
    pl = requirements.plot.length_m
    if pw is None or pl is None:
        reasons.append(PipelineFailureReason.MISSING_PLOT_SIZE)
        errors.append("Plot width_m and length_m are required for layout generation.")
        return None, reasons, errors, warnings

    if not (math.isfinite(pw) and math.isfinite(pl)) or pw <= tol or pl <= tol:
        reasons.append(PipelineFailureReason.INVALID_REQUIREMENTS)
        errors.append(f"Plot dimensions must be finite and positive, got {pw!r} x {pl!r}.")
        return None, reasons, errors, warnings

    try:
        plot = Plot(width_m=pw, length_m=pl, setbacks_m=options.setbacks_m)
    except ValueError as exc:
        reasons.append(PipelineFailureReason.INVALID_REQUIREMENTS)
        errors.append(str(exc))
        return None, reasons, errors, warnings

    if not requirements.rooms:
        reasons.append(PipelineFailureReason.EMPTY_ROOMS)
        errors.append("At least one room requirement is required.")
        return plot, reasons, errors, warnings

    for idx, req in enumerate(requirements.rooms):
        if req.floor is not None and req.floor >= requirements.floors:
            reasons.append(PipelineFailureReason.INVALID_FLOOR_ASSIGNMENT)
            errors.append(
                f"Room requirement [{idx}] ({req.type.value}) targets floor {req.floor}, "
                f"but building only has {requirements.floors} floor(s)."
            )
        if req.preferred_area_m2 is not None and not math.isfinite(req.preferred_area_m2):
            reasons.append(PipelineFailureReason.INVALID_REQUIREMENTS)
            errors.append(
                f"Room requirement [{idx}] ({req.type.value}) has non-finite preferred_area_m2."
            )

    return plot, reasons, errors, warnings


def _assign_specs_to_floors(
    specs: list[RoomSpec],
    num_floors: int,
    options: PipelineOptions,
    warnings: list[str],
) -> tuple[dict[int, list[RoomSpec]], list[StairConnectionSpec]]:
    """Deterministically distribute ``RoomSpec`` objects across ``num_floors``."""
    by_floor: dict[int, list[RoomSpec]] = {lvl: [] for lvl in range(num_floors)}

    for spec in specs:
        if spec.room_type == RoomType.STAIRCASE:
            continue
        if spec.floor_level is not None:
            assigned = spec.floor_level
        elif num_floors == 1:
            assigned = 0
        elif spec.room_type in _GROUND_PREFERRED_TYPES:
            assigned = 0
        else:
            assigned = 1
        by_floor[assigned].append(
            spec.model_copy(update={"floor_level": assigned, "floor_locked": True})
        )

    # Ensure every floor has at least one room when distributing unassigned specs.
    if num_floors > 1:
        for lvl in range(num_floors):
            if not by_floor[lvl]:
                donor = max(
                    (d for d in range(num_floors) if len(by_floor[d]) > 1),
                    key=lambda d: len(by_floor[d]),
                    default=None,
                )
                if donor is not None:
                    moved = by_floor[donor].pop()
                    by_floor[lvl].append(
                        moved.model_copy(update={"floor_level": lvl, "floor_locked": True})
                    )

    stair_connections: list[StairConnectionSpec] = []
    if num_floors > 1:
        existing_stairs = [s for s in specs if s.room_type == RoomType.STAIRCASE]
        stair_by_floor: dict[int, RoomSpec] = {}
        for idx, st in enumerate(existing_stairs):
            target = st.floor_level if st.floor_level is not None else min(idx, num_floors - 1)
            if target not in stair_by_floor:
                stair_by_floor[target] = st.model_copy(
                    update={"floor_level": target, "floor_locked": True}
                )

        existing_ids = {s.id for s in specs}
        next_idx = 1
        for lvl in range(num_floors):
            if lvl not in stair_by_floor:
                while f"stair_room_{next_idx:03d}" in existing_ids:
                    next_idx += 1
                sid = f"stair_room_{next_idx:03d}"
                existing_ids.add(sid)
                next_idx += 1
                stair_by_floor[lvl] = RoomSpec.from_type(
                    sid,
                    RoomType.STAIRCASE,
                    name=f"Staircase {lvl}",
                    floor_level=lvl,
                    floor_locked=True,
                )
                warnings.append(
                    f"Auto-added staircase room {sid!r} on floor {lvl} for multi-floor connectivity."
                )
            by_floor[lvl].append(stair_by_floor[lvl])

        for lvl in range(num_floors - 1):
            stair_connections.append(
                StairConnectionSpec(
                    stair_id=f"stair_{lvl:02d}_{lvl + 1:02d}",
                    from_level=lvl,
                    to_level=lvl + 1,
                    from_room_id=stair_by_floor[lvl].id,
                    to_room_id=stair_by_floor[lvl + 1].id,
                    shape=options.stair_shape,
                    width_m=options.stair_width_m,
                    run_m=options.stair_run_m,
                )
            )

    return by_floor, stair_connections


def _build_floor_constraint_set(
    boundary_spec: FloorLayoutSpec,
    floor_specs: list[RoomSpec],
    requirements: Requirements,
    options: PipelineOptions,
) -> LayoutConstraintSet:
    by_type: dict[RoomType, list[RoomSpec]] = {}
    for spec in floor_specs:
        by_type.setdefault(spec.room_type, []).append(spec)

    adjacencies: list[AdjacencyConstraint] = []
    seen_adj: set[tuple[str, str]] = set()
    for pref in requirements.adjacency_preferences:
        priority = ConstraintPriority.HARD if pref.required else ConstraintPriority.SOFT
        for ra in by_type.get(pref.room_a, []):
            for rb in by_type.get(pref.room_b, []):
                if ra.id == rb.id:
                    continue
                pair = (ra.id, rb.id) if ra.id < rb.id else (rb.id, ra.id)
                if pair not in seen_adj:
                    seen_adj.add(pair)
                    adjacencies.append(
                        AdjacencyConstraint(
                            room_a_id=ra.id,
                            room_b_id=rb.id,
                            priority=priority,
                            weight=1.0,
                        )
                    )

    separations: list[SeparationConstraint] = []
    seen_sep: set[tuple[str, str]] = set()
    for spref in options.separations:
        priority = ConstraintPriority.HARD if spref.required else ConstraintPriority.SOFT
        for ra in by_type.get(spref.room_a, []):
            for rb in by_type.get(spref.room_b, []):
                if ra.id == rb.id:
                    continue
                pair = (ra.id, rb.id) if ra.id < rb.id else (rb.id, ra.id)
                if pair not in seen_sep:
                    seen_sep.add(pair)
                    separations.append(
                        SeparationConstraint(
                            room_a_id=ra.id,
                            room_b_id=rb.id,
                            min_distance_m=spref.min_distance_m,
                            priority=priority,
                            weight=1.0,
                        )
                    )

    floor_restrictions = [
        FloorRestrictionConstraint(
            room_id=spec.id,
            allowed_levels=(spec.floor_level,),
            priority=ConstraintPriority.HARD,
        )
        for spec in floor_specs
        if spec.floor_level is not None and spec.floor_locked
    ]
    direction_preferences = [
        DirectionPreferenceConstraint(
            room_id=spec.id,
            direction=spec.preferred_direction,
            priority=ConstraintPriority.SOFT,
        )
        for spec in floor_specs
        if spec.preferred_direction is not None
    ]
    exterior_walls = [
        ExteriorWallConstraint(
            room_id=spec.id,
            priority=ConstraintPriority.SOFT,
        )
        for spec in floor_specs
        if spec.requires_exterior_wall
    ]

    connectivity = (
        ConnectivityConstraint(priority=ConstraintPriority.HARD)
        if options.require_connectivity
        else None
    )

    return LayoutConstraintSet(
        boundary=boundary_spec.boundary,
        floor_specs=[boundary_spec],
        room_specs=floor_specs,
        adjacencies=adjacencies,
        separations=separations,
        floor_restrictions=floor_restrictions,
        direction_preferences=direction_preferences,
        exterior_walls=exterior_walls,
        connectivity=connectivity,
    )


def generate_building_from_requirements(
    requirements: Requirements,
    *,
    options: PipelineOptions | None = None,
    interpreter_name: str | None = None,
    eps: float = DEFAULT_EPS,
) -> PipelineResult:
    """Run the end-to-end deterministic pipeline from ``Requirements`` to ``Building``."""
    tol = _reject_bool_non_finite(eps, "eps")
    if tol <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps!r}.")

    opts = options if options is not None else PipelineOptions()
    strategy = "single_floor" if requirements.floors == 1 else "multifloor"

    # Stage A & B: Input processing & normalization
    plot, norm_reasons, norm_errors, warnings = _normalize_and_validate_requirements(
        requirements, opts, tol
    )
    if norm_reasons or plot is None:
        return _fail_pipeline(norm_reasons, norm_errors, warnings=warnings)

    try:
        all_specs = expand_requirements_to_room_specs(requirements)
    except ValueError as exc:
        return _fail_pipeline(
            [PipelineFailureReason.INVALID_REQUIREMENTS],
            [str(exc)],
            warnings=warnings,
        )

    rooms_requested = len(all_specs)
    boundary = plot.buildable_area
    by_floor, stair_connections = _assign_specs_to_floors(
        all_specs, requirements.floors, opts, warnings
    )

    # Stage C: Build per-floor specs and constraint sets
    floor_requests: list[FloorPlanRequest] = []
    for lvl in range(requirements.floors):
        fspec = FloorLayoutSpec(
            floor_id=f"floor_{lvl:02d}",
            level=lvl,
            elevation_m=lvl * opts.floor_height_m,
            height_m=opts.floor_height_m,
            boundary=boundary,
        )
        try:
            cs = _build_floor_constraint_set(fspec, by_floor[lvl], requirements, opts)
        except ValueError as exc:
            return _fail_pipeline(
                [PipelineFailureReason.CONSTRAINT_ERROR],
                [str(exc)],
                warnings=warnings,
            )
        floor_requests.append(
            FloorPlanRequest(
                floor_spec=fspec,
                room_specs=by_floor[lvl],
                constraint_set=cs,
            )
        )

    # Stage D: Layout generation
    if requirements.floors == 1:
        freq = floor_requests[0]
        assert freq.constraint_set is not None
        placement = place_single_floor_rooms(
            boundary,
            freq.room_specs,
            freq.constraint_set,
            floor_level=0,
            floor_id=freq.floor_spec.floor_id,
            grid_m=opts.grid_m,
            max_candidates=opts.max_candidates_per_floor,
            eps=tol,
        )
        if not placement.success or placement.floor_layout is None:
            return _fail_pipeline(
                [PipelineFailureReason.LAYOUT_INFEASIBLE],
                list(placement.messages) or ["Single-floor room placement failed."],
                warnings=warnings,
            )

        fl = placement.floor_layout
        schema_rooms = fl.to_schema_rooms()
        footprint = _compute_floor_footprint(schema_rooms, boundary, tol)
        reserved_ids: set[str] = {opts.building_id, freq.floor_spec.floor_id or "floor_00"}
        try:
            walls, room_wall_ids = extract_atomic_walls(
                schema_rooms,
                footprint,
                id_prefix="wall_0",
                reserved_ids=reserved_ids,
                eps=tol,
            )
        except WallTopologyError as exc:
            return _fail_pipeline(
                [PipelineFailureReason.WALL_EXTRACTION_FAILED],
                [exc.message],
                warnings=warnings,
                floor_layouts={0: fl},
            )
        for w in walls:
            reserved_ids.add(w.id)
        synced_rooms = [r.model_copy(update={"wall_ids": room_wall_ids[r.id]}) for r in schema_rooms]
        for r in synced_rooms:
            reserved_ids.add(r.id)

        mf_helper_req = MultiFloorBuildingRequest(
            building_id=opts.building_id,
            name=opts.name,
            plot=plot,
            floors=[freq],
            auto_doors=opts.auto_doors,
            auto_windows=opts.auto_windows,
            grid_m=opts.grid_m,
            max_candidates_per_floor=opts.max_candidates_per_floor,
        )
        updated_walls, doors, windows, _, op_err = _populate_floor_openings(
            0,
            opts.floor_height_m,
            synced_rooms,
            walls,
            stairs_on_floor=[],
            request=mf_helper_req,
            reserved_ids=reserved_ids,
            tol=tol,
        )
        if op_err is not None:
            return _fail_pipeline(
                [PipelineFailureReason.OPENING_PLACEMENT_FAILED],
                [op_err],
                warnings=warnings,
                floor_layouts={0: fl},
            )

        floor = Floor(
            id=freq.floor_spec.floor_id or "floor_00",
            level=0,
            elevation_m=0.0,
            height_m=opts.floor_height_m,
            rooms=synced_rooms,
            walls=updated_walls,
            doors=doors,
            windows=windows,
        )
        try:
            building = Building(
                id=opts.building_id,
                name=opts.name,
                plot=plot,
                floors=[floor],
                style=requirements.style.value if requirements.style is not None else None,
            )
        except ValueError as exc:
            return _fail_pipeline(
                [PipelineFailureReason.VALIDATION_FAILED],
                [str(exc)],
                warnings=warnings,
                floor_layouts={0: fl},
            )
        floor_layouts = {0: fl}
        stairs_placed = 0
    else:
        mf_req = MultiFloorBuildingRequest(
            building_id=opts.building_id,
            name=opts.name,
            plot=plot,
            floors=floor_requests,
            stair_connections=stair_connections,
            auto_doors=opts.auto_doors,
            auto_windows=opts.auto_windows,
            grid_m=opts.grid_m,
            max_candidates_per_floor=opts.max_candidates_per_floor,
        )
        mf_res = generate_multifloor_building(mf_req, eps=tol)
        if not mf_res.success or mf_res.building is None:
            return _fail_pipeline(
                [PipelineFailureReason.MULTIFLOOR_FAILED],
                list(mf_res.messages) or ["Multi-floor building generation failed."],
                warnings=warnings,
                floor_layouts=mf_res.floor_layouts,
                validation_report=mf_res.validation_report,
            )
        building = mf_res.building
        if requirements.style is not None:
            building = building.model_copy(update={"style": requirements.style.value})
        floor_layouts = mf_res.floor_layouts
        stairs_placed = len(mf_res.stairs)

    # Stage E: Full building validation
    report = validate_building(building)
    combined_warnings = [*warnings, *(w.message for w in report.warnings)]
    rooms_placed = sum(len(fl.rooms) for fl in building.floors)
    meta = GenerationMetadata(
        strategy=strategy,
        floors_requested=requirements.floors,
        rooms_requested=rooms_requested,
        rooms_placed=rooms_placed,
        stairs_placed=stairs_placed,
        grid_m=opts.grid_m,
        interpreter_name=interpreter_name,
    )

    if not report.is_valid:
        return _fail_pipeline(
            [PipelineFailureReason.VALIDATION_FAILED],
            [err.message for err in report.errors],
            warnings=combined_warnings,
            floor_layouts=floor_layouts,
            validation_report=report,
            metadata=meta,
        )

    # Stage F: Final structured result
    return PipelineResult(
        success=True,
        building=building,
        floor_layouts=floor_layouts,
        validation_report=report,
        failure_reasons=(),
        errors=(),
        warnings=tuple(dict.fromkeys(combined_warnings)),
        follow_up_questions=(),
        metadata=meta,
    )


def generate_building_from_text(
    text: str,
    *,
    interpreter: RequirementInterpreter | None = None,
    options: PipelineOptions | None = None,
    eps: float = DEFAULT_EPS,
) -> PipelineResult:
    """Interpret natural-language text (never geometry) and run the building pipeline."""
    if interpreter is None:
        from planova.llm.interpreter import MockRequirementInterpreter

        active_interpreter: Any = MockRequirementInterpreter()
    else:
        active_interpreter = interpreter
    interp = active_interpreter.interpret(text)
    if not interp.success or interp.requirements is None:
        return _fail_pipeline(
            [PipelineFailureReason.INTERPRETATION_INCOMPLETE],
            ["Could not extract complete structured requirements from text."],
            warnings=list(interp.warnings),
            follow_up_questions=list(interp.follow_up_questions),
        )

    result = generate_building_from_requirements(
        interp.requirements,
        options=options,
        interpreter_name=interp.interpreter_name or None,
        eps=eps,
    )
    if interp.warnings:
        merged_warnings = tuple(dict.fromkeys([*interp.warnings, *result.warnings]))
        result = result.model_copy(update={"warnings": merged_warnings})
    return result
