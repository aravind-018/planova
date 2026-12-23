"""Public non-short-circuiting validation reporting layer for Planova."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from shapely.geometry import Polygon

from planova.schema.building import Building, Door, Floor
from planova.validation.invariants import (
    check_floor_order as _check_floor_order,
    check_floor_rooms as _check_floor_rooms,
    check_furniture as _check_furniture,
    check_material_refs as _check_material_refs,
    check_openings as _check_openings,
    check_reachability as _check_reachability,
    check_stairs as _check_stairs,
    check_unique_ids as _check_unique_ids,
    check_walls_and_refs as _check_walls_and_refs,
    run_building_invariants,
)
from planova.validation.models import IssueCode, Severity, ValidationIssue, ValidationReport


def check_floor_order(building: Building) -> list[ValidationIssue]:
    """Check that floor levels start at 0, are unique, and strictly increase."""
    return _check_floor_order(building, fail_fast=False)


def check_unique_ids(building: Building) -> list[ValidationIssue]:
    """Rule 1: Verify every entity ID across the building is unique."""
    return _check_unique_ids(building, fail_fast=False)


def check_material_refs(building: Building) -> list[ValidationIssue]:
    """Check that all material_id references resolve to Building.materials."""
    return _check_material_refs(building, fail_fast=False)


def check_floor_rooms(
    floor: Floor,
    buildable: Polygon,
) -> tuple[dict[str, Polygon], list[ValidationIssue]]:
    """Rules 2 & 3: Check plot containment, non-overlap, and light placement."""
    return _check_floor_rooms(floor, buildable, fail_fast=False)


def check_walls_and_refs(floor: Floor) -> list[ValidationIssue]:
    """Rule 4 & reference symmetry: Check wall validity and room_ids / wall_ids agreement."""
    return _check_walls_and_refs(floor, fail_fast=False)


def check_openings(floor: Floor) -> tuple[dict[str, list[Door]], list[ValidationIssue]]:
    """Rules 5 & 6: Check door/window wall references, fit, height, opening_ids, and overlaps."""
    return _check_openings(floor, fail_fast=False)


def check_furniture(
    floor: Floor,
    room_polys: dict[str, Polygon],
    doors_by_wall: dict[str, list[Door]],
) -> list[ValidationIssue]:
    """Rule 8: Check furniture containment, collisions, height, and door clearances."""
    return _check_furniture(floor, room_polys, doors_by_wall, fail_fast=False)


def check_stairs(
    building: Building,
    room_polys_by_floor: dict[str, dict[str, Polygon]],
) -> list[ValidationIssue]:
    """Rule 9: Check stair floor references, staircase rooms, footprints, and rise warning."""
    return _check_stairs(building, room_polys_by_floor, fail_fast=False)


def check_reachability(building: Building) -> list[ValidationIssue]:
    """Rule 7: Verify every room has a door and is reachable from a ground-floor entrance."""
    return _check_reachability(building, fail_fast=False)


def validate_building(building: Building) -> ValidationReport:
    """Run all validation rules on a Building and return every error and warning."""
    return ValidationReport(issues=run_building_invariants(building, fail_fast=False))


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
