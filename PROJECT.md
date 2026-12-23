# Planova

AI-powered residential design and 3D visualization system.

## What Planova is

Planova helps a user go from a plain-language description of a house to an editable 2D floor plan, a furnished interior and an interactive 3D model, all in one application.

Example input: "Two-storey house on a 30x40 ft plot, 3 bedrooms, living room, kitchen, 2 bathrooms, pooja room."

Flow in one line: user text -> local LLM -> structured requirements -> layout engine -> building model -> 2D editor and 3D viewer.

## Problem being solved

Residential design needs several tools and specialist knowledge (floor plans, interiors, 3D). Planova combines requirement understanding, automatic layout generation, interactive editing, interior customization and synchronized 3D in one platform, aimed at preliminary design.

## Core principles

1. The geometry engine designs the layout. The LLM only interprets text.
2. There is one shared building model. The 2D editor and 3D viewer both read from it and write to it.
3. Everything must be valid by construction: rooms inside the plot, no overlaps, doors on walls.
4. Working end to end beats advanced AI. Pretrained models and deterministic algorithms come first.

## Modules

| # | Module | Summary | Priority |
|---|--------|---------|----------|
| 1 | AI requirement interpretation | Local LLM converts text into validated requirements JSON. Asks follow-up questions when information is missing. | High |
| 2 | Layout engine | Shapely + OR-Tools. Room sizing, placement, adjacency, walls, doors, windows, stairs, multiple floors, alternative layouts, validation. | Critical |
| 3 | 2D blueprint editor | React + Konva. Select, move, resize rooms, edit walls/doors/windows, snapping, measurements, undo/redo, validation. | Critical |
| 4 | Interior design engine | Furniture library (GLB), placement, collision and clearance checks, rule-based suggestions, styles, materials, lighting. | High |
| 5 | 3D generation | Three.js / React Three Fiber. Walls, floors, ceilings, openings, stairs, roofs, multi-floor, furniture, camera navigation. | High |
| 6 | Synchronization | Shared model updates flow to 2D and 3D. Furniture and multi-floor consistency. | Critical |
| 7 | Storage and export | Projects, versions, PDF/SVG blueprints, GLB/GLTF models, screenshots. | Medium |

## In scope

- Rectangular plots
- Axis-aligned (orthogonal) walls
- Rotations of 0, 90, 180, 270 degrees only
- Multiple floors with one straight or L-shaped stair template
- Flat and simple gable roofs
- Curated low-poly furniture library; rule-based furniture suggestions
- Basic PBR materials, simple lighting
- Optional small trained components: fine-tuned requirement parser (LoRA), layout scorer

## Out of scope

- Non-rectangular or irregular plots (future work)
- Curved or diagonal walls
- Building-code or regulatory approval, soil analysis, GIS, structural engineering, cost estimation
- Photorealistic ray-traced rendering
- AI-generated 3D furniture models
- Training a generative floor-plan model as a dependency (optional side experiment only)
- Multi-user collaboration

## Constraints

- Solo developer, about 25-30 hours per week
- Development laptop: i3 11th gen, 8 GB RAM, integrated graphics (keep 3D light, use small local models)
- Training and fine-tuning run on Google Colab; inference runs locally

## Success criteria

- At least 90% of test requirements produce geometrically valid layouts
- 2D edits appear correctly in 3D
- Requirement parser produces valid JSON on at least 95% of the test prompts
- Full demo: text -> layouts -> edit 2D -> 3D -> furnish -> save -> export
