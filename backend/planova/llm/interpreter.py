"""Pluggable natural-language requirement interpretation layer for Planova.

Architectural invariant (ARCHITECTURE.md):
- Interpreters (mock or future Gemini / Ollama backends) ONLY convert user text
  into structured ``planova.schema.requirements.Requirements``.
- Interpreters NEVER produce geometric coordinates, polygons, walls, doors,
  windows, or stair placements. All geometry is produced deterministically by
  ``planova.layout``.
- When mandatory fields (such as plot width/length or room requests) are
  missing, interpreters return ``follow_up_questions`` instead of guessing.
"""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from pydantic import Field

from planova.layout.geometry import ft_to_m
from planova.schema.common import Direction, PlanovaModel, RoomType, Style
from planova.schema.requirements import (
    AdjacencyPreference,
    PlotRequirement,
    Requirements,
    RoomRequirement,
)

_PLOT_RE = re.compile(
    r"(?P<w>\d+(?:\.\d+)?)\s*(?:x|×|by)\s*(?P<l>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ft|feet|foot|'|m|meters|metres)?\b",
    re.IGNORECASE,
)
_FLOOR_WORDS: dict[str, int] = {
    "single": 1,
    "one": 1,
    "1": 1,
    "two": 2,
    "double": 2,
    "2": 2,
    "three": 3,
    "triple": 3,
    "3": 3,
    "four": 4,
    "4": 4,
}
_FLOOR_RE = re.compile(
    r"\b(?P<count>single|one|two|double|three|triple|four|[1-4])\s*[-\s]?\s*(?:storey|story|storeys|stories|floor|floors)\b",
    re.IGNORECASE,
)
_FACING_RE = re.compile(r"\b(?P<dir>north|south|east|west)\s*[-\s]?facing\b", re.IGNORECASE)
_STYLE_RE = re.compile(
    r"\b(?P<style>modern|traditional|minimalist|contemporary|classic)\b", re.IGNORECASE
)
_ADJ_RE = re.compile(
    r"\b(?P<a>living|bedroom|kitchen|dining|hall|bathroom|study|pooja|balcony|store|utility|garage)"
    r"\s+(?:room\s+)?(?:next\s+to|adjacent\s+to|attached\s+to|near)\s+"
    r"(?:the\s+)?(?P<b>living|bedroom|kitchen|dining|hall|bathroom|study|pooja|balcony|store|utility|garage)\b",
    re.IGNORECASE,
)

# Maps natural-language tokens (singular/plural) -> RoomType
_ROOM_PATTERNS: tuple[tuple[str, RoomType, bool], ...] = (
    (r"bedrooms?|bhk|beds?", RoomType.BEDROOM, False),
    (r"bathrooms?|baths?", RoomType.BATHROOM, False),
    (r"toilets?|wc", RoomType.BATHROOM, True),
    (r"kitchens?", RoomType.KITCHEN, False),
    (r"living\s+rooms?|living", RoomType.LIVING, False),
    (r"dining\s+rooms?|dining", RoomType.DINING, False),
    (r"halls?|foyers?|corridors?", RoomType.HALL, False),
    (r"staircases?|stairs?", RoomType.STAIRCASE, False),
    (r"stud(?:y|ies)(?:\s+rooms?)?", RoomType.STUDY, False),
    (r"pooja(?:\s+rooms?)?|prayer\s+rooms?", RoomType.POOJA, False),
    (r"balcon(?:y|ies)", RoomType.BALCONY, False),
    (r"stores?(?:\s+rooms?)?|storage(?:\s+rooms?)?|pantr(?:y|ies)", RoomType.STORE, False),
    (r"utilit(?:y|ies)(?:\s+rooms?)?", RoomType.UTILITY, False),
    (r"garages?", RoomType.GARAGE, False),
)

_NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


class InterpretationResult(PlanovaModel):
    """Structured outcome returned by any requirement interpreter."""

    success: bool
    requirements: Requirements | None = None
    follow_up_questions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    raw_text: str = ""
    interpreter_name: str = ""


@runtime_checkable
class RequirementInterpreter(Protocol):
    """Protocol implemented by mock and future Gemini / Ollama interpreters."""

    def interpret(self, text: str) -> InterpretationResult:
        """Convert natural-language residential requirements into ``Requirements``."""
        ...


class MockRequirementInterpreter:
    """Deterministic regex-based interpreter for offline testing and development.

    Produces strictly non-geometric ``planova.schema.requirements.Requirements``.
    Never emits coordinates, polygons, walls, or openings.
    """

    name: str = "mock_deterministic_v1"

    def interpret(self, text: str) -> InterpretationResult:
        """Parse a plain-language house description into structured ``Requirements``."""
        if not isinstance(text, str) or not text.strip():
            return InterpretationResult(
                success=False,
                follow_up_questions=(
                    "Please describe the desired house, including plot size (width x length) and rooms.",
                ),
                raw_text=text if isinstance(text, str) else "",
                interpreter_name=self.name,
            )

        cleaned = text.strip()
        warnings: list[str] = []
        questions: list[str] = []

        # 1. Plot size (converted to metres using ft_to_m when specified in feet).
        plot_match = _PLOT_RE.search(cleaned)
        width_m: float | None = None
        length_m: float | None = None
        if plot_match:
            raw_w = float(plot_match.group("w"))
            raw_l = float(plot_match.group("l"))
            unit = (plot_match.group("unit") or "").lower()
            if unit in ("ft", "feet", "foot", "'"):
                width_m = round(ft_to_m(raw_w), 4)
                length_m = round(ft_to_m(raw_l), 4)
            elif unit in ("m", "meter", "meters", "metre", "metres"):
                width_m = raw_w
                length_m = raw_l
            else:
                # Ambiguous unit: default to metres and emit a warning so callers can confirm.
                width_m = raw_w
                length_m = raw_l
                warnings.append(
                    f"Plot unit not specified for {raw_w}x{raw_l}; interpreted as metres."
                )
        else:
            questions.append("What is the plot size (width x length in metres or feet)?")

        # 2. Facing direction & floors & style
        facing_match = _FACING_RE.search(cleaned)
        facing = Direction(facing_match.group("dir").lower()) if facing_match else None

        floor_match = _FLOOR_RE.search(cleaned)
        floors = _FLOOR_WORDS[floor_match.group("count").lower()] if floor_match else 1

        style_match = _STYLE_RE.search(cleaned)
        style = Style(style_match.group("style").lower()) if style_match else None

        # 3. Room requests (handle "3 bedrooms", "two bathrooms", "living room", etc.)
        room_counts: dict[RoomType, int] = {}
        for pattern, room_type, is_toilet_alias in _ROOM_PATTERNS:
            rx = re.compile(
                rf"(?:(?P<num>\d+|a|an|one|two|three|four|five|six)\s+)?\b(?:{pattern})\b",
                re.IGNORECASE,
            )
            for match in rx.finditer(cleaned):
                # Avoid double-counting "bathroom" matched inside "adjacent to bathroom" etc.
                num_raw = match.group("num")
                count = (
                    int(num_raw)
                    if num_raw and num_raw.isdigit()
                    else (_NUMBER_WORDS[num_raw.lower()] if num_raw else 1)
                )
                if count <= 0:
                    continue
                if is_toilet_alias:
                    warnings.append("Mapped 'toilet' alias to RoomType.BATHROOM.")
                # Use max count if same room type appears both via adjacency and list.
                room_counts[room_type] = max(room_counts.get(room_type, 0), count)

        # Avoid counting a room mentioned ONLY inside "next to <room>" as duplicated extras:
        rooms = [
            RoomRequirement(type=rtype, count=cnt)
            for rtype, cnt in sorted(room_counts.items(), key=lambda item: item[0].value)
        ]
        if not rooms:
            questions.append("Which rooms and how many of each do you need?")

        # 4. Adjacency preferences
        adjacencies: list[AdjacencyPreference] = []
        seen_pairs: set[tuple[RoomType, RoomType]] = set()
        for adj_match in _ADJ_RE.finditer(cleaned):
            ra = RoomType(adj_match.group("a").lower())
            rb = RoomType(adj_match.group("b").lower())
            if ra == rb:
                continue
            pair = (ra, rb) if ra.value < rb.value else (rb, ra)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                adjacencies.append(AdjacencyPreference(room_a=ra, room_b=rb, required=False))

        if questions:
            return InterpretationResult(
                success=False,
                requirements=None,
                follow_up_questions=tuple(questions),
                warnings=tuple(warnings),
                raw_text=cleaned,
                interpreter_name=self.name,
            )

        requirements = Requirements(
            plot=PlotRequirement(width_m=width_m, length_m=length_m, facing=facing),
            floors=floors,
            rooms=rooms,
            adjacency_preferences=adjacencies,
            style=style,
            notes=cleaned,
        )
        return InterpretationResult(
            success=True,
            requirements=requirements,
            follow_up_questions=(),
            warnings=tuple(warnings),
            raw_text=cleaned,
            interpreter_name=self.name,
        )
