"""Lightweight exports for Planova validation (lazy rules import avoids cycles)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from planova.validation.models import IssueCode, Severity, ValidationIssue, ValidationReport

if TYPE_CHECKING:
    from planova.validation.rules import validate_building, validate_building_dict

__all__ = [
    "IssueCode",
    "Severity",
    "ValidationIssue",
    "ValidationReport",
    "validate_building",
    "validate_building_dict",
]


def __getattr__(name: str) -> Any:
    if name in ("validate_building", "validate_building_dict"):
        from planova.validation import rules

        return getattr(rules, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
