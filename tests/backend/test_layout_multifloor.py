"""Tests for Planova multi-floor layout orchestration and staircase alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from planova.layout import (
    AreaRange,
    DimensionRange,
    FloorLayout,
    FloorLayoutSpec,
    FloorPlanRequest,
    MultiFloorBuildingRequest,
    MultiFloorFailureReason,
    PlacedRoom,
    RoomSpec,
    StairConnectionSpec,
    generate_multifloor_building,
)
from planova.schema import (
    Building,
    Plot,
    Rect,
    RoomType,
    Setbacks,
    StairShape,
)
from planova.validation import validate_building

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _plot_10x10() -> Plot:
    return Plot(
        width_m=10.0,
        length_m=10.0,
        setbacks_m=Setbacks(front=1.0, back=1.0, left=1.0, right=1.0),
    )


def _stair_spec(rid: str, level: int) -> RoomSpec:
    return RoomSpec.from_type(
        rid,
        RoomType.STAIRCASE,
        area=AreaRange(min_m2=6.0, max_m2=20.0, target_m2=10.0),
        width=DimensionRange(min_m=1.5, max_m=4.0),
        length=DimensionRange(min_m=3.2, max_m=6.0),
        max_aspect_ratio=3.5,
        floor_level=level,
        floor_locked=True,
    )


# --- 1. Two-floor residential building ---


def test_two_floor_building_generation_and_validation() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area  # [1, 9] x [1, 9] = 8 x 8 m

    f0_rooms = [
        _stair_spec("stair_rm_0", 0),
        RoomSpec.from_type(
            "living_0",
            RoomType.LIVING,
            area=AreaRange(min_m2=14.0, max_m2=40.0, target_m2=24.0),
            width=DimensionRange(min_m=3.0, max_m=7.0),
            length=DimensionRange(min_m=3.5, max_m=8.0),
            floor_level=0,
            floor_locked=True,
        ),
        RoomSpec.from_type(
            "kitchen_0",
            RoomType.KITCHEN,
            area=AreaRange(min_m2=8.0, max_m2=25.0, target_m2=14.0),
            width=DimensionRange(min_m=2.0, max_m=6.0),
            length=DimensionRange(min_m=2.5, max_m=8.0),
            floor_level=0,
            floor_locked=True,
        ),
    ]
    f1_rooms = [
        _stair_spec("stair_rm_1", 1),
        RoomSpec.from_type(
            "bed_1a",
            RoomType.BEDROOM,
            area=AreaRange(min_m2=12.0, max_m2=35.0, target_m2=20.0),
            width=DimensionRange(min_m=2.7, max_m=7.0),
            length=DimensionRange(min_m=3.0, max_m=8.0),
            floor_level=1,
            floor_locked=True,
        ),
        RoomSpec.from_type(
            "bath_1",
            RoomType.BATHROOM,
            area=AreaRange(min_m2=4.0, max_m2=20.0, target_m2=10.0),
            width=DimensionRange(min_m=1.5, max_m=5.0),
            length=DimensionRange(min_m=2.0, max_m=8.0),
            max_aspect_ratio=4.0,
            floor_level=1,
            floor_locked=True,
        ),
    ]

    req = MultiFloorBuildingRequest(
        building_id="bld_2f",
        name="Generated 2-Storey House",
        plot=plot,
        floors=[
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
                room_specs=f0_rooms,
            ),
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
                room_specs=f1_rooms,
            ),
        ],
        stair_connections=[
            StairConnectionSpec(
                stair_id="stair_001",
                from_level=0,
                to_level=1,
                from_room_id="stair_rm_0",
                to_room_id="stair_rm_1",
                shape=StairShape.STRAIGHT,
                width_m=1.2,
                run_m=3.0,
                margin_m=0.1,
            )
        ],
    )

    res = generate_multifloor_building(req)
    assert res.success is True, f"Failed: {res.failure_reasons} {res.messages}"
    assert res.building is not None
    assert res.validation_report is not None
    assert res.validation_report.is_valid is True
    assert res.validation_report.errors == []
    assert res.validation_report.warnings == []

    # Stair stored once on floor 0, never duplicated on floor 1
    assert len(res.building.floors[0].stairs) == 1
    assert len(res.building.floors[1].stairs) == 0
    assert res.building.floors[0].stairs[0].rise_m == pytest.approx(3.0)
    assert res.building.floors[0].stairs[0].stair_room_ids == ["stair_rm_0", "stair_rm_1"]
    assert len(res.stairs) == 1
    assert res.stairs[0].from_level == 0 and res.stairs[0].to_level == 1

    # Full schema round-trip validation passes
    assert validate_building(Building.model_validate_json(res.building.model_dump_json())).is_valid is True


# --- 2. Three-floor building with different floor elevations ---


def test_three_floor_building_with_varied_elevations() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area  # 8 x 8 m

    floors = [
        FloorPlanRequest(
            floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.2, boundary=boundary),
            room_specs=[
                _stair_spec("st_0", 0),
                RoomSpec.from_type(
                    "liv_0",
                    RoomType.LIVING,
                    area=AreaRange(min_m2=18.0, max_m2=55.0, target_m2=35.0),
                    width=DimensionRange(min_m=3.0, max_m=8.0),
                    length=DimensionRange(min_m=3.5, max_m=8.0),
                    floor_level=0,
                    floor_locked=True,
                ),
            ],
        ),
        FloorPlanRequest(
            floor_spec=FloorLayoutSpec(level=1, elevation_m=3.2, height_m=2.9, boundary=boundary),
            room_specs=[
                _stair_spec("st_1", 1),
                RoomSpec.from_type(
                    "bed_1",
                    RoomType.BEDROOM,
                    area=AreaRange(min_m2=18.0, max_m2=55.0, target_m2=35.0),
                    width=DimensionRange(min_m=3.0, max_m=8.0),
                    length=DimensionRange(min_m=3.5, max_m=8.0),
                    floor_level=1,
                    floor_locked=True,
                ),
            ],
        ),
        FloorPlanRequest(
            floor_spec=FloorLayoutSpec(level=2, elevation_m=6.1, height_m=2.8, boundary=boundary),
            room_specs=[
                _stair_spec("st_2", 2),
                RoomSpec.from_type(
                    "study_2",
                    RoomType.STUDY,
                    area=AreaRange(min_m2=18.0, max_m2=55.0, target_m2=35.0),
                    width=DimensionRange(min_m=3.0, max_m=8.0),
                    length=DimensionRange(min_m=3.5, max_m=8.0),
                    floor_level=2,
                    floor_locked=True,
                ),
            ],
        ),
    ]
    req = MultiFloorBuildingRequest(
        building_id="bld_3f",
        name="3-Storey House",
        plot=plot,
        floors=floors,
        stair_connections=[
            StairConnectionSpec(
                stair_id="stair_01",
                from_level=0,
                to_level=1,
                from_room_id="st_0",
                to_room_id="st_1",
                width_m=1.2,
                run_m=3.0,
            ),
            StairConnectionSpec(
                stair_id="stair_12",
                from_level=1,
                to_level=2,
                from_room_id="st_1",
                to_room_id="st_2",
                width_m=1.2,
                run_m=3.0,
            ),
        ],
    )
    res = generate_multifloor_building(req)
    assert res.success is True, f"Failed: {res.failure_reasons} {res.messages}"
    assert res.building is not None
    assert len(res.building.floors) == 3
    assert res.building.floors[0].stairs[0].rise_m == pytest.approx(3.2)
    assert res.building.floors[1].stairs[0].rise_m == pytest.approx(2.9)
    assert res.building.floors[2].stairs == []
    # Staircase rooms across all 3 levels share identical aligned bounds
    b0 = res.floor_layouts[0].room_by_id("st_0")
    b1 = res.floor_layouts[1].room_by_id("st_1")
    b2 = res.floor_layouts[2].room_by_id("st_2")
    assert b0 is not None and b1 is not None and b2 is not None
    assert b0.bounds == b1.bounds == b2.bounds
    assert res.validation_report is not None and res.validation_report.warnings == []


# --- 3. Failure & validation scenarios ---


def test_missing_stair_connection_and_invalid_floor_order() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area
    f0 = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("s0", 0)],
    )
    f1 = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("s1", 1)],
    )

    # Missing stair connection between consecutive floors
    res_missing = generate_multifloor_building(
        MultiFloorBuildingRequest(plot=plot, floors=[f0, f1], stair_connections=[])
    )
    assert res_missing.success is False
    assert MultiFloorFailureReason.MISSING_STAIR_CONNECTION in res_missing.failure_reasons

    # Empty floors
    res_empty = generate_multifloor_building(
        MultiFloorBuildingRequest(plot=plot, floors=[], stair_connections=[])
    )
    assert res_empty.success is False
    assert MultiFloorFailureReason.EMPTY_FLOORS in res_empty.failure_reasons

    # Non-increasing elevations
    f1_flat = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=1, elevation_m=0.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("s1", 1)],
    )
    res_elev = generate_multifloor_building(
        MultiFloorBuildingRequest(
            plot=plot,
            floors=[f0, f1_flat],
            stair_connections=[
                StairConnectionSpec(
                    stair_id="st", from_level=0, to_level=1, from_room_id="s0", to_room_id="s1", width_m=1.2, run_m=3.0
                )
            ],
        )
    )
    assert res_elev.success is False
    assert MultiFloorFailureReason.INVALID_FLOOR_ELEVATIONS in res_elev.failure_reasons

    # Invalid floor order (starts at 1)
    res_order = generate_multifloor_building(
        MultiFloorBuildingRequest(plot=plot, floors=[f1], stair_connections=[])
    )
    assert res_order.success is False
    assert MultiFloorFailureReason.INVALID_FLOOR_ORDER in res_order.failure_reasons


def test_duplicate_room_ids_and_floor_boundary_violation() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area
    f0 = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("dup_room", 0)],
    )
    f1 = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("dup_room", 1)],
    )
    res_dup = generate_multifloor_building(
        MultiFloorBuildingRequest(
            plot=plot,
            floors=[f0, f1],
            stair_connections=[],
            require_consecutive_stairs=False,
        )
    )
    assert res_dup.success is False
    assert MultiFloorFailureReason.DUPLICATE_ID in res_dup.failure_reasons

    # Boundary outside plot buildable area
    bad_boundary = Rect(min_x=0.0, min_y=0.0, max_x=9.5, max_y=9.5)
    res_oob = generate_multifloor_building(
        MultiFloorBuildingRequest(
            plot=plot,
            floors=[
                FloorPlanRequest(
                    floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=bad_boundary),
                    room_specs=[RoomSpec.from_type("liv", RoomType.LIVING)],
                )
            ],
        )
    )
    assert res_oob.success is False
    assert MultiFloorFailureReason.FLOOR_PLACEMENT_FAILED in res_oob.failure_reasons


def test_invalid_stair_connection_non_staircase_and_misaligned_existing_layouts() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area

    # Non-staircase room referenced by stair
    f0_bad = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
        room_specs=[RoomSpec.from_type("not_stair", RoomType.HALL)],
    )
    f1_ok = FloorPlanRequest(
        floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
        room_specs=[_stair_spec("s1", 1)],
    )
    res_type = generate_multifloor_building(
        MultiFloorBuildingRequest(
            plot=plot,
            floors=[f0_bad, f1_ok],
            stair_connections=[
                StairConnectionSpec(
                    stair_id="st_bad",
                    from_level=0,
                    to_level=1,
                    from_room_id="not_stair",
                    to_room_id="s1",
                    width_m=1.2,
                    run_m=3.0,
                )
            ],
        )
    )
    assert res_type.success is False
    assert MultiFloorFailureReason.INVALID_STAIR_CONNECTION in res_type.failure_reasons

    # Pre-placed non-overlapping staircase rooms -> STAIR_ALIGNMENT_FAILED
    fl0_ex = FloorLayout(
        floor_id="floor_00",
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="s0",
                room_type=RoomType.STAIRCASE,
                name="Ground Stair",
                floor_level=0,
                floor_id="floor_00",
                bounds=Rect(min_x=1.0, min_y=1.0, max_x=4.0, max_y=5.0),
            )
        ],
    )
    fl1_ex = FloorLayout(
        floor_id="floor_01",
        level=1,
        boundary=boundary,
        rooms=[
            PlacedRoom(
                spec_id="s1",
                room_type=RoomType.STAIRCASE,
                name="Upper Stair",
                floor_level=1,
                floor_id="floor_01",
                bounds=Rect(min_x=6.0, min_y=5.0, max_x=9.0, max_y=9.0),
            )
        ],
    )
    res_misaligned = generate_multifloor_building(
        MultiFloorBuildingRequest(
            plot=plot,
            floors=[
                FloorPlanRequest(
                    floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
                    existing_layout=fl0_ex,
                ),
                FloorPlanRequest(
                    floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
                    existing_layout=fl1_ex,
                ),
            ],
            stair_connections=[
                StairConnectionSpec(
                    stair_id="st_mis",
                    from_level=0,
                    to_level=1,
                    from_room_id="s0",
                    to_room_id="s1",
                    width_m=1.2,
                    run_m=3.0,
                )
            ],
        )
    )
    assert res_misaligned.success is False
    assert MultiFloorFailureReason.STAIR_ALIGNMENT_FAILED in res_misaligned.failure_reasons


# --- 4. Integration with existing two_storey_house.json fixture layouts ---


def test_orchestrate_existing_two_storey_house_fixture_layouts() -> None:
    raw = _load_fixture("two_storey_house.json")
    bld = Building.model_validate(raw)
    boundary = bld.plot.buildable_area

    fl0 = FloorLayout(
        floor_id=bld.floors[0].id,
        level=0,
        boundary=boundary,
        rooms=[
            PlacedRoom.from_schema_room(r, floor_level=0, floor_id=bld.floors[0].id)
            for r in bld.floors[0].rooms
        ],
    )
    fl1 = FloorLayout(
        floor_id=bld.floors[1].id,
        level=1,
        boundary=boundary,
        rooms=[
            PlacedRoom.from_schema_room(r, floor_level=1, floor_id=bld.floors[1].id)
            for r in bld.floors[1].rooms
        ],
    )
    req = MultiFloorBuildingRequest(
        building_id="bld_rebuilt_2f",
        name="Rebuilt Two Storey House",
        plot=bld.plot,
        floors=[
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(
                    floor_id=bld.floors[0].id,
                    level=0,
                    elevation_m=bld.floors[0].elevation_m,
                    height_m=bld.floors[0].height_m,
                    boundary=boundary,
                ),
                existing_layout=fl0,
            ),
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(
                    floor_id=bld.floors[1].id,
                    level=1,
                    elevation_m=bld.floors[1].elevation_m,
                    height_m=bld.floors[1].height_m,
                    boundary=boundary,
                ),
                existing_layout=fl1,
            ),
        ],
        stair_connections=[
            StairConnectionSpec(
                stair_id="stair_001",
                from_level=0,
                to_level=1,
                from_room_id="room_003",
                to_room_id="room_007",
                shape=StairShape.STRAIGHT,
                width_m=1.2,
                run_m=3.2,
            )
        ],
    )
    res = generate_multifloor_building(req)
    assert res.success is True, f"Failed: {res.failure_reasons} {res.messages}"
    assert res.building is not None
    assert res.validation_report is not None
    assert res.validation_report.is_valid is True
    assert res.validation_report.errors == []
    assert res.validation_report.warnings == []
    assert len(res.building.floors[0].doors) >= 4
    assert len(res.building.floors[1].doors) >= 3
    assert len(res.building.floors[0].stairs) == 1
    assert len(res.building.floors[1].stairs) == 0


def test_deterministic_multifloor_generation() -> None:
    plot = _plot_10x10()
    boundary = plot.buildable_area
    req = MultiFloorBuildingRequest(
        building_id="bld_det",
        name="Deterministic House",
        plot=plot,
        floors=[
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(level=0, elevation_m=0.0, height_m=3.0, boundary=boundary),
                room_specs=[
                    _stair_spec("s0", 0),
                    RoomSpec.from_type(
                        "l0",
                        RoomType.LIVING,
                        area=AreaRange(min_m2=18.0, max_m2=55.0, target_m2=35.0),
                        width=DimensionRange(min_m=3.0, max_m=8.0),
                        length=DimensionRange(min_m=3.5, max_m=8.0),
                    ),
                ],
            ),
            FloorPlanRequest(
                floor_spec=FloorLayoutSpec(level=1, elevation_m=3.0, height_m=3.0, boundary=boundary),
                room_specs=[
                    _stair_spec("s1", 1),
                    RoomSpec.from_type(
                        "b1",
                        RoomType.BEDROOM,
                        area=AreaRange(min_m2=18.0, max_m2=55.0, target_m2=35.0),
                        width=DimensionRange(min_m=3.0, max_m=8.0),
                        length=DimensionRange(min_m=3.5, max_m=8.0),
                    ),
                ],
            ),
        ],
        stair_connections=[
            StairConnectionSpec(
                stair_id="st_det",
                from_level=0,
                to_level=1,
                from_room_id="s0",
                to_room_id="s1",
                width_m=1.2,
                run_m=3.0,
            )
        ],
    )
    r1 = generate_multifloor_building(req)
    r2 = generate_multifloor_building(req)
    assert r1.success is True and r2.success is True
    assert r1.building is not None and r2.building is not None
    assert r1.building.model_dump() == r2.building.model_dump()
