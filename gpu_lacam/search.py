"""Lazy constraint addition search for joint grid paths."""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from operator import index

import numpy as np

from ._pibt import CPU, CUDA, Cell, Config, moves

logger = logging.getLogger(__name__)


@dataclass
class SearchStats:
    configurations: int = 1
    expansions: int = 0
    constraints: int = 0


@dataclass
class SearchResult:
    status: str
    path: list[list[Cell]]
    stats: SearchStats

    @property
    def solved(self) -> bool:
        return self.status == "solved"


@dataclass
class _Node:
    config: Config
    priorities: tuple[float, ...]
    constraints: Iterator[dict[int, Cell]]


class LaCAM:
    """Find a first joint path. True cells are passable, with (row, column) coordinates."""

    def __init__(self, grid, starts, goals, *, backend="cuda", seed=0):
        self.grid = np.array(grid, dtype=bool, copy=True, order="C")
        if self.grid.ndim != 2 or not 0 < self.grid.size < 2**31 - 1:
            raise ValueError("expected a nonempty 2D grid with int32 cell indices")
        self.starts = self._config(starts)
        self.goals = self._config(goals)
        if len(self.starts) != len(self.goals) or not self.starts:
            raise ValueError("supply one start and goal per agent")
        if backend not in ("cuda", "cpu"):
            raise ValueError("backend must be 'cuda' or 'cpu'")
        self.backend = backend
        self.seed = index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")

    def _config(self, cells) -> Config:
        height, width = self.grid.shape
        result = []
        for row, col in cells:
            r, c = index(row), index(col)
            if not (0 <= r < height and 0 <= c < width and self.grid[r, c]):
                raise ValueError("positions must be on passable cells")
            result.append((r, c))
        if len(set(result)) != len(result):
            raise ValueError("each agent needs a distinct cell")
        return tuple(result)

    def _constraints(self, config, priorities):
        """Enumerate the low-level tree breadth first, starting at the empty prefix."""
        order = sorted(range(len(config)), key=priorities.__getitem__, reverse=True)
        queue = deque([{}])
        while queue:
            prefix = queue.popleft()
            yield prefix
            if len(prefix) == len(config):
                continue
            i = order[len(prefix)]
            for dst in moves(self.grid, config[i]):
                if dst in prefix.values():
                    continue
                if any(
                    config[j] == dst and cell == config[i] for j, cell in prefix.items()
                ):
                    continue
                queue.append({**prefix, i: dst})

    def solve(self, *, timeout_s=None, max_expansions=None) -> SearchResult:
        """Search until solved, the graph is exhausted, or a budget is reached."""
        started = time.monotonic()
        if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s < 0):
            raise ValueError("timeout_s must be finite and nonnegative")
        if max_expansions is not None and index(max_expansions) < 0:
            raise ValueError("max_expansions must be nonnegative")
        deadline = math.inf if timeout_s is None else started + timeout_s
        stats = SearchStats()
        parents = {self.starts: None}
        best = self.starts

        def finish(status):
            current = best
            path = []
            while current is not None:
                path.append(list(current))
                current = parents[current]
            logger.debug(
                "backend=%s status=%s expansions=%d elapsed_s=%.6f",
                self.backend,
                status,
                stats.expansions,
                time.monotonic() - started,
            )
            return SearchResult(status, path[::-1], stats)

        if self.starts == self.goals:
            return finish("solved")
        if time.monotonic() >= deadline:
            return finish("timeout")
        if max_expansions == 0:
            return finish("limit")

        engine = (
            CUDA(self.grid, self.starts, self.goals, self.seed)
            if self.backend == "cuda"
            else CPU(self.grid, self.goals, self.seed)
        )
        distances = [engine.distance(i, c) for i, c in enumerate(self.starts)]
        if max(distances) >= self.grid.size:
            return finish("unreachable")
        best_cost = sum(distances)
        initial = tuple(d / self.grid.size for d in distances)
        stack = [_Node(self.starts, initial, self._constraints(self.starts, initial))]
        while stack:
            if time.monotonic() >= deadline:
                return finish("timeout")
            if max_expansions is not None and stats.expansions >= max_expansions:
                return finish("limit")
            node = stack[-1]
            fixed = next(node.constraints, None)
            if fixed is None:
                stack.pop()
                continue
            stats.expansions += 1
            stats.constraints += bool(fixed)
            child = engine.step(node.config, node.priorities, fixed)
            # A requested destination ranks first. If backtracking displaced
            # it, reject this completion and retain the deeper prefixes.
            if any(child[i] != dst for i, dst in fixed.items()) or child in parents:
                continue
            parents[child] = node.config
            stats.configurations += 1
            if child == self.goals:
                best = child
                return finish("solved")
            cost = sum(engine.distance(i, c) for i, c in enumerate(child))
            if cost < best_cost:
                best, best_cost = child, cost
            priorities = tuple(
                priority % 1 if child[i] == self.goals[i] else priority + 1
                for i, priority in enumerate(node.priorities)
            )
            stack.append(_Node(child, priorities, self._constraints(child, priorities)))
        return finish("exhausted")
