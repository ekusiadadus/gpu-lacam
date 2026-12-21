"""One-step priority inheritance with backtracking on a four-connected grid."""

from collections import deque

import numpy as np

Cell = tuple[int, int]
Config = tuple[Cell, ...]


def moves(grid: np.ndarray, cell: Cell):
    yield cell
    row, col = cell
    height, width = grid.shape
    for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        r, c = row + dr, col + dc
        if 0 <= r < height and 0 <= c < width and grid[r, c]:
            yield r, c


class CPU:
    def __init__(self, grid, goals, seed):
        self.grid = grid
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.tables = []
        for goal in goals:
            distances = np.full(grid.shape, grid.size, dtype=np.int32)
            distances[goal] = 0
            queue = deque([goal])
            while queue:
                src = queue.popleft()
                for dst in moves(grid, src):
                    if distances[dst] == grid.size:
                        distances[dst] = distances[src] + 1
                        queue.append(dst)
            self.tables.append(distances)

    def distance(self, agent, cell):
        return int(self.tables[agent][cell])

    def step(self, positions, priorities, fixed):
        owner = {cell: i for i, cell in enumerate(positions)}
        reserved = set()
        result = {}

        def choices(i):
            cells = list(moves(self.grid, positions[i]))
            self.rng.shuffle(cells)
            cells.sort(key=lambda c: -1 if fixed.get(i) == c else self.distance(i, c))
            return iter(cells)

        for root in sorted(
            range(len(positions)), key=priorities.__getitem__, reverse=True
        ):
            if root in result:
                continue
            # A move into an undecided agent's cell delegates the next choice
            # to that agent. If it cannot move, the parent tries its next option.
            stack = [(root, choices(root))]
            while stack:
                i, options = stack[-1]
                dst = next(options, None)
                if dst is None:
                    result[i] = positions[i]
                    reserved.add(positions[i])
                    stack.pop()
                    continue
                j = owner.get(dst)
                if dst in reserved or result.get(j) == positions[i]:
                    continue
                reserved.add(dst)
                result[i] = dst
                if j is None or j in result:
                    break
                stack.append((j, choices(j)))
        return tuple(result[i] for i in range(len(positions)))


class CUDA:
    def __init__(self, grid, starts, goals, seed):
        try:
            from gpu_pibt import CudaPIBT
        except ModuleNotFoundError as exc:
            if exc.name != "gpu_pibt":
                raise
            raise ImportError(
                "Install gpu-lacam[cuda] to use the CUDA backend"
            ) from exc

        self.fixed = {}
        self.solver = CudaPIBT(
            grid, list(starts), list(goals), seed=seed, score=self._score
        )
        self.tables = self.solver.dist_tables

    def distance(self, agent, cell):
        return int(self.tables[agent].get(cell))

    def _score(self, agent, cell):
        if self.fixed.get(agent) == cell:
            return -1.0
        return self.tables[agent].get(cell)

    def step(self, positions, priorities, fixed):
        self.fixed = fixed
        return tuple(self.solver.step(list(positions), list(priorities)))
