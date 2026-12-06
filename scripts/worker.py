"""Один MPI-запуск сравнения ЛР3, ЛР5 и кольцевой версии."""

import json
from pathlib import Path
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cg_torus import conjugate_gradient_method as torus_solve
from src.cg_collective import conjugate_gradient_method as grid_solve
from src.grid_collective import Grid
from src.torus import Torus
from src.previous.cg_full import solve as full
from src.previous.cg_simple import solve as simple

world = MPI.COMM_WORLD
directory = Path(sys.argv[1])
A = b = truth = None
if world.rank == 0:
    A = np.load(directory / "A.npy")
    b = np.load(directory / "b.npy")
    truth = np.load(directory / "x.npy")
grid, torus = Grid(A, world), Torus(A, world)
b_local = grid.scatter(b, "M")
b_all = torus.broadcast(b, torus.M)
rows = []
for name in ["full", "simple", "grid", "torus"]:
    samples, errors, counts, profiles = [], [], [], []
    for trial in range(6):
        if name == "torus":
            result = torus_solve(torus, b_all)
        elif name == "grid":
            result = grid_solve(grid, b_local, grid.row, grid.col)
        else:
            result = (full if name == "full" else simple)(A, b, comm=world)
        if name == "torus":
            local = np.array(
                [torus.exchange_seconds, torus.sent_bytes, torus.exchange_calls]
            )
            profile = np.zeros(3)
            world.Reduce(local, profile, op=MPI.MAX, root=0)
        if world.rank == 0:
            error = float(np.linalg.norm(result.x - truth) / np.linalg.norm(truth))
            if not result.converged or error > 1e-7:
                world.Abort(2)
            if trial:
                samples.append(result.kernel_seconds)
                errors.append(error)
                counts.append(result.iterations)
                if name == "torus":
                    profiles.append(profile.tolist())
    if world.rank == 0:
        rows.append(
            dict(
                version=name,
                processes=world.size,
                mean_s=float(np.mean(samples)),
                std_s=float(np.std(samples, ddof=1)),
                samples_s=samples,
                iterations=counts,
                max_relative_error=max(errors),
                ring_profiles=profiles,
            )
        )
grid.free()
torus.free()
if world.rank == 0:
    print(json.dumps(dict(mpi=MPI.Get_library_version().strip(), rows=rows)))
