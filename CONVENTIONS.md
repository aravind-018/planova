# Planova Conventions

Read this file, PROJECT.md, ARCHITECTURE.md and SCHEMA.md before making changes.

## Stack

| Layer | Choice |
|-------|--------|
| Frontend | React + Vite + TypeScript (strict mode) |
| State | Zustand |
| 2D editor | react-konva (Konva); SVG for export |
| 3D | Three.js + @react-three/fiber + @react-three/drei |
| Backend | Python 3.11+, FastAPI |
| Validation | Pydantic v2 |
| Geometry | Shapely |
| Optimization | OR-Tools (CP-SAT) |
| LLM runtime | Ollama (local), small quantized model |
| ML | scikit-learn; PyTorch only in `ml/` for training |
| Database | SQLite in development; Postgres/Supabase later |
| Tests | pytest (backend), Vitest (frontend) |
| Formatting | Ruff + Black (Python), ESLint + Prettier (TypeScript) |

Use current stable releases and pin exact versions in `requirements.txt` / `package-lock.json`.

## Repository layout

```
planova/
  backend/
    planova/           # python package (see ARCHITECTURE.md)
    pyproject.toml
    requirements.txt
  frontend/
    src/
  ml/                  # training notebooks and scripts (Colab), no runtime code
  docs/                # notes, screenshots, report material
  tests/
    fixtures/          # example buildings and requirement inputs
    backend/
  assets/
    furniture/         # GLB files + LICENSES.md
    textures/
  PROJECT.md  ARCHITECTURE.md  CONVENTIONS.md  SCHEMA.md  README.md
```

## Rules for the agent

1. **Ask before adding any dependency** (pip or npm). State what it is for and why the existing stack cannot do it.
2. **Ask before changing the schema**, folder structure or coordinate conventions. These are frozen unless the developer approves.
3. **Stay inside the files named in the task.** Do not refactor unrelated code.
4. **Plan first** for any task touching more than two files. Show the plan before editing.
5. **Write tests for every geometry function** and every model-update function. Include failing cases (overlap, door off a wall, negative size).
6. **Run the tests** before saying a task is done, and report the results.
7. **No business logic in API routes.** Routes call functions in the domain packages.
8. **The LLM never generates coordinates.** Do not add code that asks the model for geometry.
9. **Never mutate canvas or 3D objects as the source of truth.** Update the building model, then re-render.
10. **Keep the RAM budget in mind.** The development machine has 8 GB. Avoid heavy dependencies, large assets and background services.
11. **No secrets in the repo.** Use `.env` and keep it in `.gitignore`.
12. **Keep changes small.** Prefer several small commits over one large change.

## Naming

- Python: `snake_case` for functions and variables, `PascalCase` for classes, modules lowercase.
- TypeScript: `camelCase` for functions and variables, `PascalCase` for components and types, files `PascalCase.tsx` for components and `camelCase.ts` for others.
- JSON fields: `snake_case` in the building model and requirements (matches Pydantic); the generated TypeScript types keep the same field names to avoid mapping bugs.
- IDs: prefixed strings such as `room_001`, `wall_014`, `door_003`, `floor_00`.
- Units in names when ambiguous: `width_m`, `area_m2`, `height_m`.
- Angles in degrees; name them `rotation_deg`.

## Code style

- Python: type hints on all function signatures, docstrings for public functions, functions under about 40 lines where practical, no global mutable state.
- TypeScript: no `any`; prefer discriminated unions for commands and tools; pure functions for model updates.
- Use floating tolerance constants (for example `EPS = 1e-6`) for geometry comparisons. Never compare floats with `==`.
- Snap geometry to a grid (default 0.05 m) where possible to avoid sliver gaps.

## Testing

- Every geometry function has pytest tests, including edge cases.
- Fixtures live in `tests/fixtures/`. Validate every fixture against the schema in a test.
- Layout engine: a parametrized test runs the requirement test set and checks the validity rules (inside plot, no overlaps, minimum areas, door on wall, every room reachable).
- Frontend: Vitest for model-update functions, undo/redo and unit conversions.
- Do not mark a task finished with failing tests.

## Git workflow

- `main` is always working.
- One branch per task: `feat/<short-name>`, `fix/<short-name>`.
- Commit before each agent run, and commit when tests pass.
- Commit messages: `type: short description` (for example `feat: add wall generation from rooms`).

## Performance guidelines (8 GB RAM, integrated GPU)

- Low-poly GLB furniture, compressed textures, instanced meshes where possible.
- Limit dynamic shadows; bake or simplify lighting.
- Load the LLM only when needed; use the mock LLM for normal development.

## Definition of done for a task

- Code implemented, within the requested files
- Tests added and passing
- No new dependencies without approval
- Docs or comments updated if behaviour changed
- Short summary of what changed and what to test manually
