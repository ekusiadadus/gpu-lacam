from itertools import permutations
import os

import numpy as np
import pytest

from gpu_lacam import LaCAM


@pytest.fixture(params=["cpu"] + (["cuda"] if os.getenv("TEST_CUDA") == "1" else []))
def backend(request):
    return request.param


def validate(grid, path, starts, goals):
    assert path[0] == starts
    assert path[-1] == goals
    for old, new in zip(path, path[1:]):
        assert len(set(new)) == len(new) == len(starts)
        edges = set(zip(old, new, strict=True))
        for a, b in edges:
            assert grid[b]
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1
            assert a == b or (b, a) not in edges


def test_detour(backend):
    grid = np.ones((4, 5), dtype=bool)
    grid[1:3, 2] = False
    starts = [(2, 0), (2, 4), (1, 1)]
    goals = [(2, 4), (2, 0), (1, 3)]
    solver = LaCAM(grid, starts, goals, backend=backend, seed=7)
    result = solver.solve()
    assert result.solved
    validate(grid, result.path, starts, goals)
    assert result == solver.solve()


def test_constraints_can_resolve_a_blocked_move(backend):
    grid = np.array([[1, 1, 1], [0, 1, 0]], dtype=bool)
    starts = [(0, 0), (0, 2)]
    goals = list(reversed(starts))
    result = LaCAM(grid, starts, goals, backend=backend).solve()
    assert result.solved and result.stats.constraints > 0
    validate(grid, result.path, starts, goals)


def test_search_limits(backend):
    solver = LaCAM(np.ones((1, 5), bool), [(0, 0)], [(0, 4)], backend=backend)
    assert solver.solve(timeout_s=0).status == "timeout"
    assert solver.solve(max_expansions=0).path == [[(0, 0)]]
    partial = solver.solve(max_expansions=2)
    assert not partial.solved and partial.status == "limit"
    assert partial.stats.expansions == 2
    assert partial.path[-1] == [(0, 2)]


def test_initial_state_and_disconnected_cells(backend):
    grid = np.array([[1, 0, 1]], bool)
    start = [(0, 0)]
    assert LaCAM(grid, start, start, backend=backend).solve().path == [start]
    assert LaCAM(grid, start, [(0, 2)], backend=backend).solve().status == "unreachable"


def test_rotations_and_impossible_swaps(backend):
    # A fully occupied square permits only cyclic shifts.
    grid = np.ones((2, 2), bool)
    starts = [(0, 0), (1, 0), (1, 1), (0, 1)]
    possible = [starts[i:] + starts[:i] for i in range(4)]
    for goal in permutations(starts):
        result = LaCAM(grid, starts, goal, backend=backend).solve()
        if list(goal) in possible:
            assert result.solved
            validate(grid, result.path, starts, list(goal))
        else:
            assert result.status == "exhausted"


def test_invalid_inputs():
    grid = np.array([[1, 1, 0]], bool)
    for starts in ([(0, 0)] * 2, [(0, 0)], [(0, 0), (0, 2)], [(0, -1), (0, 0)]):
        with pytest.raises(ValueError):
            LaCAM(grid, starts, [(0, 0), (0, 1)], backend="cpu")


@pytest.mark.skipif(os.getenv("TEST_CUDA") != "1", reason="requires CUDA")
def test_cpu_cuda_agreement():
    grid = np.ones((5, 7), bool)
    grid[1:3, 3] = False
    rng = np.random.default_rng(17)
    for seed in range(12):

        def draw():
            return [
                divmod(int(p), 7)
                for p in rng.choice(np.flatnonzero(grid), 8, replace=False)
            ]

        starts, goals = draw(), draw()

        def run(device):
            return LaCAM(grid, starts, goals, backend=device, seed=seed).solve(
                max_expansions=80
            )

        cpu = run("cpu")
        assert cpu == run("cuda")
        validate(grid, cpu.path, starts, cpu.path[-1])
