"""Tests for Planova analytical staircase positioning and validation helpers."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from planova.layout import (
    DEFAULT_STAIR_MARGIN_M,
    attach_stair_to_floor,
    make_rect_polygon,
    place_stair_between_floors,
    stair_anchor_bounds,
    stair_footprint_rect,
    validate_stair_placement,
)
from planova.schema import (
    EPS,
    Building,
    Floor,
    Point2D,
    Rect,
    Room,
    RoomType,
    Stair,
    StairShape,
)
from planova.validation import validate_building
from planova.validation.geometry import polygon_covers, polygon_to_shapely, stair_footprint

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _make_stair_room(
    room_id: str,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    room_type: RoomType = RoomType.STAIRCASE,
) -> Room:
    return Room(
        id=room_id,
        type=room_type,
        name=f"Room {room_id}",
        polygon=make_rect_polygon(min_x, min_y, max_x, max_y),
    )


def _make_floor_pair(
    from_rect: tuple[float, float, float, float] = (1.0, 6.0, 5.0, 11.0),
    to_rect: tuple[float, float, float, float] = (1.0, 6.0, 5.0, 11.0),
    *,
    from_elev: float = 0.0,
    to_elev: float = 3.0,
    from_type: RoomType = RoomType.STAIRCASE,
    to_type: RoomType = RoomType.STAIRCASE,
    from_level: int = 0,
    to_level: int = 1,
) -> tuple[Floor, Floor, Room, Room]:
    r_from = _make_stair_room("room_s0", *from_rect, room_type=from_type)
    r_to = _make_stair_room("room_s1", *to_rect, room_type=to_type)
    f_from = Floor(
        id="floor_00",
        level=from_level,
        elevation_m=from_elev,
        height_m=3.0,
        rooms=[r_from],
    )
    f_to = Floor(
        id="floor_01",
        level=to_level,
        elevation_m=to_elev,
        height_m=3.0,
        rooms=[r_to],
    )
    return f_from, f_to, r_from, r_to


# --- 1–5. Shapes, footprints, and rotations ---


def test_straight_stair_footprint_and_helper_parity() -> None:
    pos = Point2D(x=1.5, y=6.5)
    rect = stair_footprint_rect(pos, width_m=1.2, run_m=3.2, rotation_deg=0)
    poly = stair_footprint(pos, width_m=1.2, run_m=3.2, rotation_deg=0)
    assert rect == Rect(min_x=1.5, min_y=6.5, max_x=2.7, max_y=9.7)
    assert (rect.min_x, rect.min_y, rect.max_x, rect.max_y) == pytest.approx(poly.bounds)


def test_l_shaped_stair_uses_rectangular_envelope() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair()
    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_l",
        shape=StairShape.L_SHAPED,
        width_m=2.0,
        run_m=3.0,
    )
    assert stair is not None
    assert stair.shape == StairShape.L_SHAPED
    rect = stair_footprint_rect(stair.position, stair.width_m, stair.run_m, stair.rotation_deg)
    assert (rect.max_x - rect.min_x) == pytest.approx(2.0)
    assert (rect.max_y - rect.min_y) == pytest.approx(3.0)
    assert stair.position == Point2D(x=2.0, y=7.0)


def test_u_shaped_stair_rejected() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair()
    with pytest.raises(ValueError, match="u_shaped"):
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id="stair_u",
            shape="u_shaped",  # type: ignore[arg-type]
            width_m=2.0,
            run_m=3.0,
        )

    bad_stair = Stair.model_construct(
        id="stair_u_bad",
        shape="u_shaped",
        position=Point2D(x=1.5, y=6.5),
        rotation_deg=0,
        width_m=1.2,
        run_m=3.0,
        from_floor_id="floor_00",
        to_floor_id="floor_01",
        stair_room_ids=["room_s0", "room_s1"],
        rise_m=3.0,
    )
    issues = validate_stair_placement(bad_stair, f_from, f_to)
    assert any("u_shaped" in msg for msg in issues)


@pytest.mark.parametrize(
    ("rotation_deg", "expected_max_x", "expected_max_y"),
    [
        (0, 2.2, 5.0),
        (90, 4.0, 3.2),
        (180, 2.2, 5.0),
        (270, 4.0, 3.2),
    ],
)
def test_all_four_rotations_and_width_run_swaps(
    rotation_deg: Any,
    expected_max_x: float,
    expected_max_y: float,
) -> None:
    pos = Point2D(x=1.0, y=2.0)
    rect = stair_footprint_rect(pos, width_m=1.2, run_m=3.0, rotation_deg=rotation_deg)
    assert rect.min_x == pytest.approx(1.0)
    assert rect.min_y == pytest.approx(2.0)
    assert rect.max_x == pytest.approx(expected_max_x)
    assert rect.max_y == pytest.approx(expected_max_y)


def test_explicit_rotation_180_and_270_metadata_preserved() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair()
    for rot in (180, 270):
        stair = place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id=f"stair_{rot}",
            width_m=1.2,
            run_m=3.0,
            rotation_deg=rot,  # type: ignore[arg-type]
        )
        assert stair is not None
        assert stair.rotation_deg == rot


# --- 6–16. Geometry, overlap, tight fit, boundary, explicit vs auto ---


def test_rectangular_and_non_square_room_auto_rotation() -> None:
    # Wide short room: 0 deg (1.2 x 3.2) fails, 90 deg (3.2 x 1.2) succeeds.
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 4.0, 2.0),
        to_rect=(0.0, 0.0, 4.0, 2.0),
    )
    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_rot",
        width_m=1.2,
        run_m=3.2,
    )
    assert stair is not None
    assert stair.rotation_deg == 90
    assert stair.position.x == pytest.approx(0.4)
    assert stair.position.y == pytest.approx(0.4)


def test_deterministic_orientation_prefers_zero_before_ninety() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 5.0, 5.0),
        to_rect=(0.0, 0.0, 5.0, 5.0),
    )
    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_pref",
        width_m=1.2,
        run_m=3.0,
    )
    assert stair is not None
    assert stair.rotation_deg == 0
    assert stair.position == Point2D(x=1.9, y=1.0)


def test_partial_overlap_and_no_common_overlap() -> None:
    # Overlap region is [2.0, 5.0] x [1.0, 4.0] (3.0 x 3.0)
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 5.0, 4.0),
        to_rect=(2.0, 1.0, 7.0, 5.0),
    )
    bounds = stair_anchor_bounds(r_from, r_to, width_m=1.0, run_m=2.0, rotation_deg=0)
    assert bounds == pytest.approx((2.0, 1.0, 4.0, 2.0))

    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_ov",
        width_m=1.0,
        run_m=2.0,
    )
    assert stair is not None
    assert stair.position == Point2D(x=3.0, y=1.5)

    # Disjoint rooms -> None
    f_d0, f_d1, r_d0, r_d1 = _make_floor_pair(
        from_rect=(0.0, 0.0, 2.0, 3.0),
        to_rect=(2.0, 0.0, 4.0, 3.0),
    )
    assert stair_anchor_bounds(r_d0, r_d1, width_m=1.0, run_m=2.0, rotation_deg=0) is None
    assert (
        place_stair_between_floors(
            f_d0,
            f_d1,
            r_d0,
            r_d1,
            stair_id="stair_disjoint",
            width_m=1.0,
            run_m=2.0,
        )
        is None
    )


def test_exact_tight_fit_and_boundary_contact() -> None:
    assert DEFAULT_STAIR_MARGIN_M == 0.0
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(1.0, 2.0, 2.2, 5.0),
        to_rect=(1.0, 2.0, 2.2, 5.0),
    )
    bounds = stair_anchor_bounds(r_from, r_to, width_m=1.2, run_m=3.0, rotation_deg=0)
    assert bounds == pytest.approx((1.0, 2.0, 1.0, 2.0))

    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_tight",
        width_m=1.2,
        run_m=3.0,
    )
    assert stair is not None
    assert stair.position == Point2D(x=1.0, y=2.0)
    assert validate_stair_placement(stair, f_from, f_to) == []


def test_insufficient_room_dimensions_returns_none() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 2.0, 2.0),
        to_rect=(0.0, 0.0, 2.0, 2.0),
    )
    assert (
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id="stair_big",
            width_m=1.2,
            run_m=2.5,
        )
        is None
    )


def test_margin_reduces_usable_region() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 2.0, 4.0),
        to_rect=(0.0, 0.0, 2.0, 4.0),
    )
    assert stair_anchor_bounds(r_from, r_to, width_m=1.5, run_m=3.0, rotation_deg=0, margin_m=0.3) is None
    assert stair_anchor_bounds(r_from, r_to, width_m=1.4, run_m=3.0, rotation_deg=0, margin_m=0.3) == pytest.approx(
        (0.3, 0.3, 0.3, 0.7)
    )


def test_explicit_valid_and_invalid_positions_and_no_grid_snap() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(1.0, 6.0, 5.0, 11.0),
        to_rect=(1.0, 6.0, 5.0, 11.0),
    )
    # Non-0.05-multiple coordinates are preserved verbatim (no automatic grid snap).
    explicit_pos = Point2D(x=1.23, y=6.17)
    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_exp",
        width_m=1.2,
        run_m=3.2,
        position=explicit_pos,
        rotation_deg=0,
    )
    assert stair is not None
    assert stair.position == explicit_pos

    # Invalid explicit position (extends past x=5.0) returns None without adjustment.
    assert (
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id="stair_bad_pos",
            width_m=1.2,
            run_m=3.2,
            position=Point2D(x=4.2, y=6.5),
            rotation_deg=0,
        )
        is None
    )

    # Explicit position violating margin returns None.
    assert (
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id="stair_margin_fail",
            width_m=1.2,
            run_m=3.2,
            position=Point2D(x=1.0, y=6.5),
            margin_m=0.2,
            rotation_deg=0,
        )
        is None
    )


def test_auto_centering_not_grid_snapped() -> None:
    # Usable x=[0, 3.0], width=1.23 -> center anchor = (3.0 - 1.23)/2 = 0.885
    f_from, f_to, r_from, r_to = _make_floor_pair(
        from_rect=(0.0, 0.0, 3.0, 4.0),
        to_rect=(0.0, 0.0, 3.0, 4.0),
    )
    stair = place_stair_between_floors(
        f_from,
        f_to,
        r_from,
        r_to,
        stair_id="stair_exact",
        width_m=1.23,
        run_m=2.11,
    )
    assert stair is not None
    assert stair.position.x == pytest.approx(0.885, abs=1e-12)
    assert stair.position.y == pytest.approx(0.945, abs=1e-12)


# --- 17–21. Input validation errors ---


@pytest.mark.parametrize("bad_dim", [0.0, -1.0, EPS * 0.5, math.nan, math.inf, -math.inf, True, False])
def test_invalid_dimensions_rejected(bad_dim: Any) -> None:
    with pytest.raises(ValueError):
        stair_footprint_rect(Point2D(x=0.0, y=0.0), width_m=bad_dim, run_m=2.0, rotation_deg=0)
    with pytest.raises(ValueError):
        stair_footprint_rect(Point2D(x=0.0, y=0.0), width_m=1.0, run_m=bad_dim, rotation_deg=0)


@pytest.mark.parametrize("bad_rot", [45, 360, -90, 0.0, "0", True, False])
def test_invalid_and_boolean_rotation_rejected(bad_rot: Any) -> None:
    with pytest.raises(ValueError, match="rotation_deg"):
        stair_footprint_rect(Point2D(x=0.0, y=0.0), width_m=1.0, run_m=2.0, rotation_deg=bad_rot)


@pytest.mark.parametrize("bad_coord", [math.nan, math.inf, -math.inf, True])
def test_non_finite_coordinates_rejected(bad_coord: Any) -> None:
    bad_pt = Point2D.model_construct(x=bad_coord, y=0.0)
    with pytest.raises(ValueError):
        stair_footprint_rect(bad_pt, width_m=1.0, run_m=2.0, rotation_deg=0)

    f_from, f_to, r_from, r_to = _make_floor_pair()
    with pytest.raises(ValueError):
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_to,
            stair_id="stair_nf",
            width_m=1.0,
            run_m=2.0,
            position=bad_pt,
        )


def test_negative_margin_and_invalid_eps_rejected() -> None:
    _, _, r_from, r_to = _make_floor_pair()
    with pytest.raises(ValueError, match="margin_m"):
        stair_anchor_bounds(r_from, r_to, width_m=1.0, run_m=2.0, rotation_deg=0, margin_m=-0.1)
    with pytest.raises(ValueError, match="eps"):
        stair_anchor_bounds(r_from, r_to, width_m=1.0, run_m=2.0, rotation_deg=0, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        stair_anchor_bounds(r_from, r_to, width_m=1.0, run_m=2.0, rotation_deg=0, eps=-1e-6)


# --- 22–29. Floor references, rooms, elevations, and rise ---


def test_invalid_floor_ids_membership_and_room_types_rejected() -> None:
    f_from, f_to, r_from, r_to = _make_floor_pair()

    # Same floor
    with pytest.raises(ValueError, match="distinct floors"):
        place_stair_between_floors(
            f_from,
            f_from,
            r_from,
            r_to,
            stair_id="stair_same_fl",
            width_m=1.0,
            run_m=2.0,
        )

    # Same room ID
    with pytest.raises(ValueError, match="distinct staircase rooms"):
        place_stair_between_floors(
            f_from,
            f_to,
            r_from,
            r_from,
            stair_id="stair_same_rm",
            width_m=1.0,
            run_m=2.0,
        )

    # Wrong floor membership
    stranger = _make_stair_room("room_stranger", 1.0, 6.0, 5.0, 11.0)
    with pytest.raises(ValueError, match="does not belong"):
        place_stair_between_floors(
            f_from,
            f_to,
            stranger,
            r_to,
            stair_id="stair_mem",
            width_m=1.0,
            run_m=2.0,
        )

    # Spoofed room matching ID but different polygon
    spoofed = r_from.model_copy(update={"polygon": make_rect_polygon(0.0, 0.0, 9.0, 9.0)})
    with pytest.raises(ValueError, match="does not match"):
        place_stair_between_floors(
            f_from,
            f_to,
            spoofed,
            r_to,
            stair_id="stair_spoof",
            width_m=1.0,
            run_m=2.0,
        )

    # Non-staircase room type
    f_bad0, f_bad1, r_bad0, r_bad1 = _make_floor_pair(from_type=RoomType.HALL)
    with pytest.raises(ValueError, match="staircase"):
        place_stair_between_floors(
            f_bad0,
            f_bad1,
            r_bad0,
            r_bad1,
            stair_id="stair_type",
            width_m=1.0,
            run_m=2.0,
        )


def test_elevation_ascending_equal_descending_and_rise_rules() -> None:
    # Equal elevations rejected (both ascending=True and ascending=False)
    f0, f1, r0, r1 = _make_floor_pair(from_elev=3.0, to_elev=3.0)
    with pytest.raises(ValueError, match="must be above"):
        place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_eq", width_m=1.0, run_m=2.0)
    with pytest.raises(ValueError, match="Cannot derive positive stair rise"):
        place_stair_between_floors(
            f0,
            f1,
            r0,
            r1,
            stair_id="stair_eq2",
            width_m=1.0,
            run_m=2.0,
            require_ascending=False,
        )

    # Descending rejected by default, allowed when require_ascending=False
    fd0, fd1, rd0, rd1 = _make_floor_pair(from_elev=6.0, to_elev=3.0, from_level=2, to_level=1)
    with pytest.raises(ValueError, match="must be above"):
        place_stair_between_floors(fd0, fd1, rd0, rd1, stair_id="stair_desc", width_m=1.0, run_m=2.0)
    desc_stair = place_stair_between_floors(
        fd0,
        fd1,
        rd0,
        rd1,
        stair_id="stair_desc_ok",
        width_m=1.0,
        run_m=2.0,
        require_ascending=False,
    )
    assert desc_stair is not None
    assert desc_stair.rise_m == pytest.approx(3.0)
    assert validate_stair_placement(desc_stair, fd0, fd1, require_ascending=False) == []
    assert validate_stair_placement(desc_stair, fd0, fd1, require_ascending=True) != []

    # Non-consecutive levels are allowed by schema
    fn0, fn1, rn0, rn1 = _make_floor_pair(from_elev=0.0, to_elev=6.0, from_level=0, to_level=2)
    skip_stair = place_stair_between_floors(
        fn0,
        fn1,
        rn0,
        rn1,
        stair_id="stair_skip",
        width_m=1.0,
        run_m=2.0,
    )
    assert skip_stair is not None
    assert skip_stair.rise_m == pytest.approx(6.0)

    # Explicit rise mismatch rejected under strict_rise=True, accepted under strict_rise=False
    fa0, fa1, ra0, ra1 = _make_floor_pair(from_elev=0.0, to_elev=3.0)
    with pytest.raises(ValueError, match="rise_m"):
        place_stair_between_floors(
            fa0,
            fa1,
            ra0,
            ra1,
            stair_id="stair_bad_rise",
            width_m=1.0,
            run_m=2.0,
            rise_m=2.5,
        )
    lax_stair = place_stair_between_floors(
        fa0,
        fa1,
        ra0,
        ra1,
        stair_id="stair_lax_rise",
        width_m=1.0,
        run_m=2.0,
        rise_m=2.5,
        strict_rise=False,
    )
    assert lax_stair is not None
    assert lax_stair.rise_m == pytest.approx(2.5)
    assert validate_stair_placement(lax_stair, fa0, fa1, strict_rise=False) == []
    assert any("rise_m" in msg for msg in validate_stair_placement(lax_stair, fa0, fa1, strict_rise=True))


# --- 30–36. IDs, attachment, non-mutation, EPS, determinism ---


def test_reserved_and_existing_stair_id_collisions_rejected() -> None:
    f0, f1, r0, r1 = _make_floor_pair()
    with pytest.raises(ValueError, match="reserved_ids"):
        place_stair_between_floors(
            f0,
            f1,
            r0,
            r1,
            stair_id="stair_001",
            width_m=1.0,
            run_m=2.0,
            reserved_ids={"stair_001"},
        )
    with pytest.raises(ValueError, match="already exists"):
        place_stair_between_floors(
            f0,
            f1,
            r0,
            r1,
            stair_id="room_s0",
            width_m=1.0,
            run_m=2.0,
        )

    existing = place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_dup", width_m=1.0, run_m=2.0)
    assert existing is not None
    f0_with = attach_stair_to_floor(f0, existing)
    with pytest.raises(ValueError, match="already exists"):
        place_stair_between_floors(
            f0_with,
            f1,
            r0,
            r1,
            stair_id="stair_dup",
            width_m=1.0,
            run_m=2.0,
        )


def test_attach_stair_copy_semantics_duplicate_and_non_mutation() -> None:
    f0, f1, r0, r1 = _make_floor_pair()
    orig_f0 = copy.deepcopy(f0.model_dump())
    orig_f1 = copy.deepcopy(f1.model_dump())
    orig_r0 = copy.deepcopy(r0.model_dump())
    orig_r1 = copy.deepcopy(r1.model_dump())

    stair = place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_att", width_m=1.2, run_m=3.0)
    assert stair is not None
    orig_stair = copy.deepcopy(stair.model_dump())

    updated = attach_stair_to_floor(f0, stair)
    assert updated is not f0
    assert len(f0.stairs) == 0
    assert len(updated.stairs) == 1
    assert updated.stairs[0].id == "stair_att"
    assert updated.rooms == f0.rooms
    assert f0.model_dump() == orig_f0
    assert f1.model_dump() == orig_f1
    assert r0.model_dump() == orig_r0
    assert r1.model_dump() == orig_r1
    assert stair.model_dump() == orig_stair

    # Duplicate attachment rejected
    with pytest.raises(ValueError, match="already exists"):
        attach_stair_to_floor(updated, stair)

    # Wrong hosting floor rejected
    with pytest.raises(ValueError, match="from_floor_id"):
        attach_stair_to_floor(f1, stair)


def test_eps_boundary_clamp_and_rejection() -> None:
    f0, f1, r0, r1 = _make_floor_pair(
        from_rect=(1.0, 2.0, 2.2, 5.0),
        to_rect=(1.0, 2.0, 2.2, 5.0),
    )
    # Slightly wider than room, within EPS -> clamped to single midpoint anchor (no inverted bounds).
    bounds = stair_anchor_bounds(r0, r1, width_m=1.2 + EPS * 0.5, run_m=3.0, rotation_deg=0)
    assert bounds is not None
    assert bounds[0] == bounds[2]
    assert bounds[1] == bounds[3]
    stair = place_stair_between_floors(
        f0,
        f1,
        r0,
        r1,
        stair_id="stair_eps",
        width_m=1.2 + EPS * 0.5,
        run_m=3.0,
    )
    assert stair is not None
    assert polygon_covers(polygon_to_shapely(r0.polygon), stair_footprint(stair.position, stair.width_m, stair.run_m, stair.rotation_deg))

    # Over EPS -> rejected as infeasible (None).
    assert stair_anchor_bounds(r0, r1, width_m=1.2 + EPS * 1.5, run_m=3.0, rotation_deg=0) is None
    assert (
        place_stair_between_floors(
            f0,
            f1,
            r0,
            r1,
            stair_id="stair_eps_fail",
            width_m=1.2 + EPS * 1.5,
            run_m=3.0,
        )
        is None
    )


def test_deterministic_repeated_results() -> None:
    f0, f1, r0, r1 = _make_floor_pair()
    first = place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_det", width_m=1.2, run_m=3.2)
    second = place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_det", width_m=1.2, run_m=3.2)
    assert first is not None and second is not None
    assert first.model_dump() == second.model_dump()


def test_validate_stair_placement_reports_mismatches() -> None:
    f0, f1, r0, r1 = _make_floor_pair()
    stair = place_stair_between_floors(f0, f1, r0, r1, stair_id="stair_ok", width_m=1.2, run_m=3.0)
    assert stair is not None
    assert validate_stair_placement(stair, f0, f1) == []

    wrong_from = stair.model_copy(update={"from_floor_id": "floor_99"})
    assert any("from_floor_id" in msg for msg in validate_stair_placement(wrong_from, f0, f1))

    outside = stair.model_copy(update={"position": Point2D(x=4.5, y=6.5)})
    issues = validate_stair_placement(outside, f0, f1)
    assert len(issues) == 2
    assert all("outside room" in msg for msg in issues)


# --- Integration with two_storey_house.json ---


def test_two_storey_house_fixture_stair_integration() -> None:
    raw = _load_fixture("two_storey_house.json")
    raw["floors"][0]["stairs"] = []
    floor_0 = Floor.model_validate(raw["floors"][0])
    floor_1 = Floor.model_validate(raw["floors"][1])
    room_from = next(r for r in floor_0.rooms if r.id == "room_003")
    room_to = next(r for r in floor_1.rooms if r.id == "room_007")

    generated = place_stair_between_floors(
        floor_0,
        floor_1,
        room_from,
        room_to,
        stair_id="stair_001",
        shape=StairShape.STRAIGHT,
        width_m=1.2,
        run_m=3.2,
    )
    assert generated is not None
    assert generated.from_floor_id == "floor_00"
    assert generated.to_floor_id == "floor_01"
    assert generated.stair_room_ids == ["room_003", "room_007"]
    assert generated.rise_m == pytest.approx(3.0)
    assert generated.rotation_deg == 0
    assert generated.position == Point2D(x=2.4, y=6.9)
    assert validate_stair_placement(generated, floor_0, floor_1) == []

    updated_floor_0 = attach_stair_to_floor(floor_0, generated)
    assert len(floor_0.stairs) == 0
    assert len(updated_floor_0.stairs) == 1
    assert len(floor_1.stairs) == 0

    rebuilt_dict = json.loads(json.dumps(_load_fixture("two_storey_house.json")))
    rebuilt_dict["floors"][0] = json.loads(updated_floor_0.model_dump_json())

    validated = Building.model_validate(rebuilt_dict)
    report = validate_building(validated)
    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []

    fp = stair_footprint(generated.position, generated.width_m, generated.run_m, generated.rotation_deg)
    assert polygon_covers(polygon_to_shapely(room_from.polygon), fp)
    assert polygon_covers(polygon_to_shapely(room_to.polygon), fp)
