# GPU LaCAM

Find collision-free paths for multiple agents on a four-connected grid.
LaCAM explores joint configurations on the CPU. The CUDA backend uses
[gpu-pibt](https://github.com/ekusiadadus/gpu-pibt) for distance tables
and one-step planning with priority inheritance and backtracking. A CPU
backend is available for systems without CUDA.

## Install

Use Python 3.11 or later. For the CUDA backend, use Linux x86-64 with an
NVIDIA GPU and a CUDA 12.4-compatible driver.

```sh
git clone https://github.com/ekusiadadus/gpu-lacam.git
cd gpu-lacam
python -m pip install '.[cuda]'
```

For CPU use, install with `python -m pip install .` and pass
`backend="cpu"` to the planner.

## Example

```python
import numpy as np
from gpu_lacam import LaCAM

grid = np.ones((4, 5), dtype=bool)
grid[1:3, 2] = False
starts = [(2, 0), (2, 4), (1, 1)]
goals = [(2, 4), (2, 0), (1, 3)]

planner = LaCAM(grid, starts, goals, backend="cuda", seed=7)
result = planner.solve(max_expansions=500)
print(result.status, result.stats)
if result.solved:
    for step, positions in enumerate(result.path):
        print(step, positions)
```

Each position is a `(row, column)` pair. A true cell is passable.
Each agent may wait or move one cell horizontally or vertically. Two agents
cannot occupy the same cell or swap cells in a single step. Longer rotations
are allowed. The order of agents stays the same throughout a path.

## Search and results

The search tries an unconstrained move first. At each configuration it
lazily enumerates constraints fixing the destinations of successive agents.
A proposed move must satisfy every constraint in the current prefix. The
first solution ends the search. Path length is not optimized.

| Status | Meaning |
| --- | --- |
| `solved` | All agents reached their goals. |
| `unreachable` | A start and goal are in different connected components. |
| `exhausted` | The joint search space has been exhausted. |
| `limit` | The requested number of proposals has been evaluated. |
| `timeout` | The time budget has elapsed. |

The path includes the starting configuration. Always check `result.solved`.
An unsuccessful search returns a partial path with the smallest total
remaining distance seen so far. Use `max_expansions` or `timeout_s` to
bound the search on larger grids. Timeouts are checked between proposals,
so a running operation can exceed the requested time.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

With the CUDA extra installed, run `TEST_CUDA=1 python -m pytest -q` to
exercise both backends and compare their results.
