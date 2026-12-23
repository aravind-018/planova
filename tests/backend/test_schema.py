"""Tests for Planova Pydantic schema models and building invariants."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from planova.schema import (
    DOOR_CLEARANCE_M,
    Building,
    PlotRequirement,
    Requirements,
    RoomRequirement,
    RoomType,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"

VALID_FIXTURES = [
    "1bhk_single_floor.json",
    "3bhk_single_floor.json",
    "two_storey_house.json",
]

INVALID_FIXTURES = [
    ("invalid_overlapping_rooms.json", "overlap"),
    ("invalid_door_off_wall.json", "does not fit on wall"),
    ("invalid_negative_dimension.json", "greater than 0"),
    ("invalid_unconnected_upper_floor.json", "Unreachable rooms"),
]


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("fixture_name", VALID_FIXTURES)
def test_valid_fixtures_validate(fixture_name: str) -> None:
    """Every valid building fixture must pass Building validation."""
    raw = _load_fixture(fixture_name)
    building = Building.model_validate(raw)
    assert building.units == "metres"
    assert len(building.floors) >= 1


@pytest.mark.parametrize("fixture_name", VALID_FIXTURES)
def test_computed_fields_round_trip_with_extra_forbid(fixture_name: str) -> None:
    """model_dump_json() output including computed fields must validate again cleanly."""
    raw = _load_fixture(fixture_name)
    building = Building.model_validate(raw)
    dumped_json = building.model_dump_json()
    dumped_data = json.loads(dumped_json)

    assert "buildable_area" in dumped_data["plot"]
    assert "area_m2" in dumped_data["floors"][0]["rooms"][0]

    reloaded = Building.model_validate_json(dumped_json)
    assert reloaded.plot.buildable_area == building.plot.buildable_area
    assert reloaded.floors[0].rooms[0].area_m2 == building.floors[0].rooms[0].area_m2

    # Stale derived values are recomputed instead of failing or drifting.
    tampered = copy.deepcopy(dumped_data)
    tampered["floors"][0]["rooms"][0]["area_m2"] = 999.0
    tampered["plot"]["buildable_area"] = {
        "min_x": 0.0,
        "min_y": 0.0,
        "max_x": 999.0,
        "max_y": 999.0,
    }
    recomputed = Building.model_validate(tampered)
    assert recomputed.floors[0].rooms[0].area_m2 == building.floors[0].rooms[0].area_m2
    assert recomputed.plot.buildable_area == building.plot.buildable_area


def test_unknown_extra_field_still_forbidden() -> None:
    """Truly unknown fields must still be rejected by extra='forbid'."""
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["unexpected_key"] = 123
    with pytest.raises(ValidationError) as exc_info:
        Building.model_validate(raw)
    assert exc_info.value.errors()[0]["type"] == "extra_forbidden"


def test_room_type_includes_hall_and_staircase() -> None:
    """RoomType must include 'hall' and 'staircase'."""
    assert RoomType.HALL.value == "hall"
    assert RoomType.STAIRCASE.value == "staircase"


@pytest.mark.parametrize(("fixture_name", "expected_fragment"), INVALID_FIXTURES)
def test_invalid_fixtures_fail_for_single_intended_reason(
    fixture_name: str, expected_fragment: str
) -> None:
    """Each invalid fixture must fail with exactly one error for its intended reason."""
    raw = _load_fixture(fixture_name)
    with pytest.raises(ValidationError) as exc_info:
        Building.model_validate(raw)
    errors = exc_info.value.errors()
    assert len(errors) == 1, f"Expected 1 error for {fixture_name}, got: {errors}"
    assert expected_fragment in errors[0]["msg"]


def test_door_missing_wall_id_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["doors"][0]["wall_id"] = "wall_999"
    with pytest.raises(ValidationError, match="missing wall_id"):
        Building.model_validate(raw)


def test_overlapping_openings_on_same_wall_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["windows"].append(
        {
            "id": "win_overlap",
            "wall_id": "wall_001",
            "offset_m": 2.2,
            "width_m": 1.0,
            "height_m": 1.2,
            "sill_height_m": 0.9,
        }
    )
    raw["floors"][0]["walls"][0]["opening_ids"].append("win_overlap")
    with pytest.raises(ValidationError, match="overlap on wall"):
        Building.model_validate(raw)


def test_room_outside_buildable_area_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["plot"]["setbacks_m"]["left"] = 2.0
    with pytest.raises(ValidationError, match="outside buildable area"):
        Building.model_validate(raw)


def test_non_axis_aligned_wall_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["walls"][0]["end"] = {"x": 5.0, "y": 1.5}
    with pytest.raises(ValidationError, match="axis-aligned"):
        Building.model_validate(raw)


def test_zero_length_wall_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["walls"][0]["end"] = {"x": 1.0, "y": 1.0}
    with pytest.raises(ValidationError, match="positive length"):
        Building.model_validate(raw)


def test_clockwise_room_polygon_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["polygon"].reverse()
    with pytest.raises(ValidationError, match="counter-clockwise"):
        Building.model_validate(raw)


def test_duplicate_id_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["windows"][0]["id"] = "door_001"
    with pytest.raises(ValidationError, match="Duplicate ID"):
        Building.model_validate(raw)


def test_wall_ids_mismatch_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["wall_ids"].pop()
    with pytest.raises(ValidationError, match="wall_ids"):
        Building.model_validate(raw)


def test_wall_room_ids_mismatch_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["walls"][8]["room_ids"] = ["room_001"]
    with pytest.raises(ValidationError, match="room_ids"):
        Building.model_validate(raw)


def test_wall_opening_ids_mismatch_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["walls"][0]["opening_ids"] = []
    with pytest.raises(ValidationError, match="opening_ids"):
        Building.model_validate(raw)


def test_upper_floor_without_stair_rejected() -> None:
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][0]["stairs"] = []
    with pytest.raises(ValidationError, match="Unreachable rooms"):
        Building.model_validate(raw)


def test_stair_footprint_outside_upper_room_rejected() -> None:
    raw = _load_fixture("two_storey_house.json")
    # Shift upper staircase room east so stair footprint at x=[1.5, 2.7] is outside it.
    raw["floors"][0]["stairs"][0]["position"] = {"x": 4.2, "y": 6.5}
    with pytest.raises(ValidationError, match="footprint lies outside room"):
        Building.model_validate(raw)


def test_stair_non_staircase_room_rejected() -> None:
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][1]["rooms"][2]["type"] = "hall"
    with pytest.raises(ValidationError, match="must both have type 'staircase'"):
        Building.model_validate(raw)


def test_stair_missing_target_floor_rejected() -> None:
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][0]["stairs"][0]["to_floor_id"] = "floor_99"
    with pytest.raises(ValidationError, match="missing to_floor_id"):
        Building.model_validate(raw)


def test_furniture_blocking_door_clearance_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    # Door door_001 sits at x=[2.5, 3.5], y=1.0; clearance extends into room_001 to y=1.8.
    assert DOOR_CLEARANCE_M == 0.8
    raw["floors"][0]["rooms"][0]["furniture"][0]["position"] = {"x": 3.0, "y": 2.2}
    with pytest.raises(ValidationError, match="blocks clearance zone for door"):
        Building.model_validate(raw)


def test_furniture_outside_room_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["furniture"][0]["position"] = {"x": 1.1, "y": 3.3}
    with pytest.raises(ValidationError, match="lies outside room"):
        Building.model_validate(raw)


def test_furniture_collision_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["furniture"][1]["position"] = {"x": 2.2, "y": 3.2}
    with pytest.raises(ValidationError, match="collides with"):
        Building.model_validate(raw)


def test_invalid_rotation_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["rooms"][0]["furniture"][0]["rotation_deg"] = 45
    with pytest.raises(ValidationError):
        Building.model_validate(raw)


def test_negative_wall_thickness_and_setback_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["floors"][0]["walls"][0]["thickness_m"] = -0.23
    with pytest.raises(ValidationError):
        Building.model_validate(raw)

    raw = _load_fixture("1bhk_single_floor.json")
    raw["plot"]["setbacks_m"]["front"] = -1.0
    with pytest.raises(ValidationError):
        Building.model_validate(raw)


def test_room_without_door_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    # Remove door_004 from bathroom (room_004) and from wall_013.opening_ids.
    raw["floors"][0]["doors"] = [d for d in raw["floors"][0]["doors"] if d["id"] != "door_004"]
    for wall in raw["floors"][0]["walls"]:
        if wall["id"] == "wall_013":
            wall["opening_ids"] = []
    with pytest.raises(ValidationError, match="has no door"):
        Building.model_validate(raw)


def test_invalid_hex_colour_rejected() -> None:
    raw = _load_fixture("1bhk_single_floor.json")
    raw["materials"][0]["colour"] = "beige"
    with pytest.raises(ValidationError, match="hex string"):
        Building.model_validate(raw)


def test_requirements_valid_and_invalid() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=9.15, length_m=12.2, facing=None),
        floors=2,
        rooms=[
            RoomRequirement(type=RoomType.BEDROOM, count=3),
            RoomRequirement(type=RoomType.HALL, count=1),
            RoomRequirement(type=RoomType.STAIRCASE, count=1),
        ],
    )
    assert req.floors == 2
    assert req.plot.facing is None

    with pytest.raises(ValidationError):
        RoomRequirement(type=RoomType.BEDROOM, count=0)

    with pytest.raises(ValidationError):
        PlotRequirement(width_m=-5.0, length_m=10.0)
