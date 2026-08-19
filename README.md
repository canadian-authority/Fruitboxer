# Fruitboxer

> **A closed-loop computer-vision and combinatorial-search system for Fruit Box—not a scripted browser bot.** Fruitboxer reconstructs a validated 10 × 17 board from raw canvas pixels, searches the resulting state space for high-scoring move sequences, and projects symbolic rectangles back into browser coordinates for execution.

**Representative result:** on the included 170-apple board, the 5-second search portfolio removed **99 apples**, compared with **87** for the deterministic greedy baseline. The search is anytime and heuristic; it does not claim that 99 is optimal.

![Captured Fruit Box canvas](fruit_box_canvas.png)

## System at a glance

```mermaid
flowchart LR
    A[HTML5 canvas pixels] --> B[Board localization<br/>color projections + blob validation]
    B --> C[Grid reconstruction<br/>apple segmentation + OCR templates]
    C --> D[10 x 17 symbolic state]
    D --> E[Move generator<br/>2-D prefix sums]
    E --> F[Search<br/>greedy / random restart / beam / DFS]
    F --> G[Rectangle sequence]
    G --> H[Coordinate projection<br/>grid cells to viewport]
    H --> I[Playwright drag actions]

    J[Saved board JSON] --> D
    F --> K[Offline benchmark output]
```

The architectural boundary is important: `search_solver.py` accepts board JSON and has no browser, OCR, or third-party runtime dependency. Playwright is an input/output adapter for the full perception–planning–action loop.

## Why this is a search problem

A Fruit Box state is a grid of digits. A move selects any axis-aligned rectangle whose **current** digit sum is exactly 10, scores one point per nonzero cell inside it, and replaces those cells with zero.

For a 10 × 17 board there are

```text
C(11, 2) × C(18, 2) = 55 × 153 = 8,415
```

possible rectangles to consider at each state. Two 2-D prefix tables—one for digit sums and one for live-apple counts—make each rectangle query O(1). Because cell values are nonnegative, enumeration also stops extending a rectangle as soon as its sum exceeds 10.

Finding a legal rectangle is the easy part. Choosing an effective **sequence** is difficult because each move changes the rectangles available later: a locally attractive move can destroy useful combinations, while zeroed cells can make new, larger rectangles feasible. The solver therefore treats a flattened board as a state and explores competing paths under a time budget.

## Search algorithms

`search_solver.py` is the standalone experimentation harness. All strategies share the same prefix-sum move generator and prioritize moves that remove more apples.

| Strategy | Role | Search control |
|---|---|---|
| Greedy | Deterministic baseline | Always takes the highest-ranked current rectangle. |
| Weighted random restart | Anytime live solver | Starts with a greedy pass, then repeatedly samples from the best 4–18 moves with weight proportional to `apples³`. `--seed` repeats the stochastic choice stream. |
| Beam search | Breadth-limited state search | Keeps the best `K` partial states per depth, caps moves expanded per state, and deduplicates immutable tuple states. |
| Bounded DFS | Depth-oriented alternative | Uses a branch cap, a transposition table, and the optimistic bound `score + remaining_apples` to prune paths that cannot beat the incumbent. |

The end-to-end agent in `fruitboxer.py` uses weighted random restarts and retains the best sequence found when its deadline expires. The other strategies remain isolated in `search_solver.py` for comparison and tuning.

## Sample result

Command:

```powershell
python search_solver.py examples\sample_board.json --algorithm all --time 5 --seed 1 --print-moves
```

Representative local run (the timed strategies can vary with machine speed):

| Strategy | Apples removed | Moves | Search time |
|---|---:|---:|---:|
| Greedy | 87 / 170 | 35 | 0.02 s |
| Beam | 92 / 170 | 37 | 1.92 s |
| Bounded DFS | 89 / 170 | 36 | 1.38 s |
| Weighted random restart | **99 / 170** | 42 | 1.66 s |

The `all` mode shares the five-second budget across beam search, DFS, and random restarts after running the greedy baseline. It prints the winning rectangle sequence using 1-based inclusive row and column coordinates.

## From pixels to a board

The perception stage does more than send a screenshot to OCR:

1. **Locate the board.** `board_finder.py` segments the pale board background, smooths row/column projections to tolerate apples cutting holes in the mask, and falls back to canvas-relative geometry if needed.
2. **Confirm the game has started.** Connected-component analysis counts red apple blobs; the title screen is rejected until the dense live grid appears.
3. **Recover the grid.** Red segmentation locates all 170 apple centers and estimates row/column spacing from their geometry.
4. **Isolate digits.** White components near each apple center are rendered into a high-contrast image, excluding the surrounding grid.
5. **Self-calibrate OCR.** Tesseract boxes provide weak labels for one-to-one glyphs. Similar 32 × 32 normalized glyphs are clustered into templates, and every component is then classified by template error before being assigned to a grid cell.
6. **Validate before acting.** The pipeline requires exactly 10 rows × 17 readable digits. An incomplete board aborts execution rather than issuing uncertain drags.

| Raw board crop | Digit-only vision input |
|---|---|
| ![Detected board](fruit_box_board.png) | ![High-contrast digit extraction](debug_vision.png) |

For actuation, detected apple centers are scaled from crop coordinates into the live viewport. Drag padding is derived from median grid spacing rather than fixed pixels, so browser size changes do not invalidate the move geometry.

## Run it

### Search only—no browser required

Python 3.10+ is sufficient for the standalone search harness:

```powershell
python search_solver.py examples\sample_board.json --algorithm all --time 5 --seed 1
```

To run the same production solver used by the live agent:

```bat
run_fruitboxer.bat --board-json examples\sample_board.json --solve-time 2 --seed 1 --print-moves
```

### Full vision pipeline, without executing moves

Requirements:

- Python 3.10+
- Brave, Chrome, Edge, Chromium, or Playwright's Chromium
- Tesseract OCR on `PATH`, or configured with `TESSERACT_CMD`
- Packages in `requirements.txt`

On Windows:

```bat
setup_venv.bat
run_fruitboxer.bat --no-execute --solve-time 5 --seed 1 --print-moves
```

If no Chromium browser is already available, install Playwright's copy with:

```powershell
python -m playwright install chromium
```

Remove `--no-execute` to apply the planned rectangles in the game. Use `--headless` for a hidden browser, `--keep-open` to inspect the final state, or `--brave-path <path>` when the browser executable is not discoverable.

## Repository map

| Path | Responsibility |
|---|---|
| `board_finder.py` | Browser launch, canvas capture, board segmentation, live-board validation, and coordinate transforms. |
| `fruitboxer.py` | Digit reconstruction, template-assisted OCR, production random-restart solver, and Playwright actuation. |
| `search_solver.py` | Pure state-space search harness with greedy, random-restart, beam, and bounded-DFS strategies. |
| `examples/sample_board.json` | Checked-in 10 × 17 board for offline experiments. |
| `tests/` | Solver validity and browser-navigation retry tests. |

## Verification

```powershell
python -m unittest discover -s tests -v
```

The solver tests replay every returned rectangle against the evolving state, assert that each selected sum is exactly 10, and verify that the reported score equals the apples actually removed.

## Current scope

- Search is heuristic and time-bounded; it reports the best sequence found, not a proof of optimality.
- Vision is specialized for the current 17 × 10 Fruit Box rendering and digits 1–9.
- The safety boundary is deliberate: OCR or grid-validation failure prevents browser execution.

Licensed under the [MIT License](LICENSE).
