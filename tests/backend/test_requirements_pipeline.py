"""Tests for Planova mock requirement interpreter and end-to-end generation pipeline."""

from __future__ import annotations

import pytest

from planova.layout import (
    PipelineFailureReason,
    PipelineOptions,
    PipelineResult,
    SeparationPreference,
    generate_building_from_requirements,
    generate_building_from_text,
)
from planova.llm import (
    InterpretationResult,
    MockRequirementInterpreter,
    RequirementInterpreter,
)
from planova.schema import (
    AdjacencyPreference,
    Direction,
    PlotRequirement,
    Requirements,
    RoomRequirement,
    RoomType,
    Setbacks,
    Style,
)
from planova.validation import validate_building


# --- Mock requirement interpreter ---


def test_mock_interpreter_implements_protocol_and_parses_feet_prompt() -> None:
    interp = MockRequirementInterpreter()
    assert isinstance(interp, RequirementInterpreter)

    text = (
        "Two-storey modern house on a 30x40 ft plot, east facing, "
        "2 bedrooms, living room, kitchen next to dining, 1 bathroom."
    )
    res = interp.interpret(text)
    assert res.success is True
    assert res.requirements is not None
    req = res.requirements
    assert req.floors == 2
    assert req.plot.facing == Direction.EAST
    assert req.style == Style.MODERN
    assert req.plot.width_m == pytest.approx(9.144, abs=1e-3)
    assert req.plot.length_m == pytest.approx(12.192, abs=1e-3)

    counts = {r.type: r.count for r in req.rooms}
    assert counts[RoomType.BEDROOM] == 2
    assert counts[RoomType.LIVING] == 1
    assert counts[RoomType.KITCHEN] == 1
    assert counts[RoomType.DINING] == 1
    assert counts[RoomType.BATHROOM] == 1

    assert any(
        {a.room_a, a.room_b} == {RoomType.KITCHEN, RoomType.DINING}
        for a in req.adjacency_preferences
    )
    # No geometry fields exist on Requirements
    dumped = req.model_dump()
    assert "polygon" not in dumped
    assert "walls" not in dumped
    assert "doors" not in dumped


def test_mock_interpreter_returns_follow_up_questions_when_incomplete() -> None:
    interp = MockRequirementInterpreter()

    res_empty = interp.interpret("   ")
    assert res_empty.success is False
    assert res_empty.requirements is None
    assert len(res_empty.follow_up_questions) >= 1

    res_no_plot = interp.interpret("I want 2 bedrooms, a living room and kitchen")
    assert res_no_plot.success is False
    assert any("plot" in q.lower() for q in res_no_plot.follow_up_questions)

    res_no_rooms = interp.interpret("House on a 10x12 m plot")
    assert res_no_rooms.success is False
    assert any("room" in q.lower() for q in res_no_rooms.follow_up_questions)


# --- Single-floor & multi-floor end-to-end generation ---


def test_valid_single_floor_pipeline_generation_and_json_round_trip() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=10.0, length_m=8.0, facing=Direction.NORTH),
        floors=1,
        rooms=[
            RoomRequirement(type=RoomType.LIVING, count=1, preferred_direction=Direction.NORTH),
            RoomRequirement(type=RoomType.KITCHEN, count=1),
            RoomRequirement(type=RoomType.BEDROOM, count=1),
        ],
        adjacency_preferences=[
            AdjacencyPreference(room_a=RoomType.LIVING, room_b=RoomType.KITCHEN, required=True)
        ],
        style=Style.MODERN,
    )
    opts = PipelineOptions(
        building_id="bld_1f_pipe",
        name="1BHK Pipeline House",
        setbacks_m=Setbacks(front=0.5, back=0.5, left=0.5, right=0.5),
    )
    res = generate_building_from_requirements(req, options=opts)
    assert res.success is True, f"Errors: {res.failure_reasons} {res.errors}"
    assert res.building is not None
    assert res.validation_report is not None
    assert res.validation_report.is_valid is True
    assert res.validation_report.errors == []
    assert res.building.style == "modern"
    assert res.metadata is not None
    assert res.metadata.strategy == "single_floor"
    assert res.metadata.rooms_placed == 3
    assert res.metadata.stairs_placed == 0
    assert len(res.building.floors) == 1
    assert len(res.building.floors[0].doors) >= 3

    # Full PipelineResult JSON round-trip
    raw_json = res.model_dump_json()
    reloaded = PipelineResult.model_validate_json(raw_json)
    assert reloaded.success is True
    assert reloaded.building is not None
    assert 0 in reloaded.floor_layouts
    assert validate_building(reloaded.building).is_valid is True


def test_valid_multifloor_pipeline_auto_adds_stairs_and_validates() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=10.0, length_m=10.0, facing=Direction.EAST),
        floors=2,
        rooms=[
            RoomRequirement(type=RoomType.LIVING, count=1),
            RoomRequirement(type=RoomType.KITCHEN, count=1),
            RoomRequirement(type=RoomType.BEDROOM, count=1),
        ],
        style=Style.TRADITIONAL,
    )
    opts = PipelineOptions(
        building_id="bld_2f_pipe",
        name="2F Pipeline House",
        setbacks_m=Setbacks(front=1.0, back=1.0, left=1.0, right=1.0),
    )
    res = generate_building_from_requirements(req, options=opts)
    assert res.success is True, f"Errors: {res.failure_reasons} {res.errors}"
    assert res.building is not None
    assert res.validation_report is not None
    assert res.validation_report.is_valid is True
    assert res.validation_report.errors == []
    assert res.metadata is not None
    assert res.metadata.strategy == "multifloor"
    assert res.metadata.stairs_placed == 1
    assert len(res.building.floors) == 2
    assert len(res.building.floors[0].stairs) == 1
    assert len(res.building.floors[1].stairs) == 0
    assert any("Auto-added staircase room" in w for w in res.warnings)
    assert res.building.style == "traditional"


def test_end_to_end_text_to_building_pipeline() -> None:
    text = "Single-storey modern house on a 10x8 m plot with 1 living room, 1 bedroom, and 1 kitchen."
    res = generate_building_from_text(
        text,
        options=PipelineOptions(building_id="bld_txt", name="Text House"),
    )
    assert res.success is True, f"Errors: {res.failure_reasons} {res.errors} {res.follow_up_questions}"
    assert res.building is not None
    assert res.validation_report is not None and res.validation_report.is_valid is True
    assert res.metadata is not None
    assert res.metadata.interpreter_name == "mock_deterministic_v1"


def test_text_to_building_incomplete_returns_follow_ups() -> None:
    res = generate_building_from_text("Make me a nice house with 2 bedrooms")
    assert res.success is False
    assert res.building is None
    assert PipelineFailureReason.INTERPRETATION_INCOMPLETE in res.failure_reasons
    assert len(res.follow_up_questions) >= 1


def test_custom_interpreter_injection() -> None:
    class StubInterpreter:
        def interpret(self, text: str) -> InterpretationResult:
            return InterpretationResult(
                success=True,
                requirements=Requirements(
                    plot=PlotRequirement(width_m=6.0, length_m=6.0),
                    floors=1,
                    rooms=[RoomRequirement(type=RoomType.LIVING, count=1)],
                ),
                interpreter_name="stub_gemini_mock",
            )

    res = generate_building_from_text("anything", interpreter=StubInterpreter())
    assert res.success is True
    assert res.metadata is not None
    assert res.metadata.interpreter_name == "stub_gemini_mock"


# --- Normalization, failures, contradictions, determinism ---


def test_missing_plot_empty_rooms_and_invalid_floor_assignment() -> None:
    # Missing plot size
    r_no_plot = generate_building_from_requirements(
        Requirements(
            plot=PlotRequirement(width_m=None, length_m=None),
            floors=1,
            rooms=[RoomRequirement(type=RoomType.LIVING, count=1)],
        )
    )
    assert r_no_plot.success is False
    assert PipelineFailureReason.MISSING_PLOT_SIZE in r_no_plot.failure_reasons

    # Empty rooms
    r_empty = generate_building_from_requirements(
        Requirements(plot=PlotRequirement(width_m=10.0, length_m=10.0), floors=1, rooms=[])
    )
    assert r_empty.success is False
    assert PipelineFailureReason.EMPTY_ROOMS in r_empty.failure_reasons

    # Invalid floor assignment (floor=2 on 2-floor building)
    r_floor = generate_building_from_requirements(
        Requirements(
            plot=PlotRequirement(width_m=10.0, length_m=10.0),
            floors=2,
            rooms=[RoomRequirement(type=RoomType.BEDROOM, count=1, floor=2)],
        )
    )
    assert r_floor.success is False
    assert PipelineFailureReason.INVALID_FLOOR_ASSIGNMENT in r_floor.failure_reasons


def test_infeasible_layout_and_contradictory_constraints() -> None:
    # Tiny plot cannot fit 3 bedrooms
    r_tiny = generate_building_from_requirements(
        Requirements(
            plot=PlotRequirement(width_m=4.0, length_m=4.0),
            floors=1,
            rooms=[RoomRequirement(type=RoomType.BEDROOM, count=3)],
        )
    )
    assert r_tiny.success is False
    assert r_tiny.building is None
    assert PipelineFailureReason.LAYOUT_INFEASIBLE in r_tiny.failure_reasons

    # Contradictory HARD adjacency + HARD separation
    r_conflict = generate_building_from_requirements(
        Requirements(
            plot=PlotRequirement(width_m=10.0, length_m=10.0),
            floors=1,
            rooms=[
                RoomRequirement(type=RoomType.LIVING, count=1),
                RoomRequirement(type=RoomType.KITCHEN, count=1),
            ],
            adjacency_preferences=[
                AdjacencyPreference(room_a=RoomType.LIVING, room_b=RoomType.KITCHEN, required=True)
            ],
        ),
        options=PipelineOptions(
            separations=[
                SeparationPreference(
                    room_a=RoomType.LIVING,
                    room_b=RoomType.KITCHEN,
                    min_distance_m=1.0,
                    required=True,
                )
            ]
        ),
    )
    assert r_conflict.success is False
    assert PipelineFailureReason.CONSTRAINT_ERROR in r_conflict.failure_reasons


def test_deterministic_repeated_pipeline_generation() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=10.0, length_m=8.0),
        floors=1,
        rooms=[
            RoomRequirement(type=RoomType.LIVING, count=1),
            RoomRequirement(type=RoomType.KITCHEN, count=1),
        ],
    )
    opts = PipelineOptions(building_id="bld_det_pipe", name="Det House")
    r1 = generate_building_from_requirements(req, options=opts)
    r2 = generate_building_from_requirements(req, options=opts)
    assert r1.success is True and r2.success is True
    assert r1.model_dump() == r2.model_dump()


def test_invalid_setbacks_and_eps_handling() -> None:
    req = Requirements(
        plot=PlotRequirement(width_m=4.0, length_m=4.0),
        floors=1,
        rooms=[RoomRequirement(type=RoomType.OTHER, count=1)],
    )
    r_sb = generate_building_from_requirements(
        req,
        options=PipelineOptions(setbacks_m=Setbacks(front=2.0, back=2.0, left=0.0, right=0.0)),
    )
    assert r_sb.success is False
    assert PipelineFailureReason.INVALID_REQUIREMENTS in r_sb.failure_reasons

    with pytest.raises(ValueError, match="eps"):
        generate_building_from_requirements(req, eps=0.0)
