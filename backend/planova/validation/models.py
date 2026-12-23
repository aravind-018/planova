"""Structured issue and report types for Planova building validation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, computed_field


class Severity(str, Enum):
    """Severity level of a validation issue."""

    ERROR = "error"
    WARNING = "warning"


class IssueCode(str, Enum):
    """Machine-readable codes for schema, geometry, and consistency checks."""

    SCHEMA_INVALID = "schema_invalid"
    FLOOR_ORDER = "floor_order"
    DUPLICATE_ID = "duplicate_id"
    MATERIAL_MISSING = "material_missing"
    ROOM_OUTSIDE_PLOT = "room_outside_plot"
    ROOM_OVERLAP = "room_overlap"
    WALL_INVALID = "wall_invalid"
    REF_MISMATCH = "ref_mismatch"
    OPENING_OFF_WALL = "opening_off_wall"
    OPENING_OVERLAP = "opening_overlap"
    OPENING_HEIGHT = "opening_height"
    FURNITURE_OUTSIDE_ROOM = "furniture_outside_room"
    FURNITURE_COLLISION = "furniture_collision"
    FURNITURE_HEIGHT = "furniture_height"
    FURNITURE_ROOM_MISMATCH = "furniture_room_mismatch"
    DOOR_BLOCKED = "door_blocked"
    STAIR_INVALID = "stair_invalid"
    ROOM_NO_DOOR = "room_no_door"
    NO_ENTRANCE = "no_entrance"
    UNREACHABLE_ROOM = "unreachable_room"
    STAIR_RISE_MISMATCH = "stair_rise_mismatch"
    WALL_KIND_MISMATCH = "wall_kind_mismatch"
    LIGHT_OUTSIDE_ROOM = "light_outside_room"


class ValidationIssue(BaseModel):
    """Single validation finding referencing affected entities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: IssueCode
    severity: Severity = Severity.ERROR
    message: str
    floor_id: str | None = None
    entity_ids: tuple[str, ...] = Field(default_factory=tuple)


class ValidationReport(BaseModel):
    """Aggregated result of validating a Building model or raw payload."""

    model_config = ConfigDict(extra="forbid")

    issues: list[ValidationIssue] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_valid(self) -> bool:
        """Return True when no ERROR-severity issues are present (warnings allowed)."""
        return all(issue.severity != Severity.ERROR for issue in self.issues)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errors(self) -> list[ValidationIssue]:
        """Return only ERROR-severity issues."""
        return [issue for issue in self.issues if issue.severity == Severity.ERROR]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return only WARNING-severity issues."""
        return [issue for issue in self.issues if issue.severity == Severity.WARNING]
