"""Демонстрация тора, умножение и решение СЛАУ методом CG."""

import argparse
import json

import numpy as np
from mpi4py import MPI

from src.cg_torus import conjugate_gradient_method
from src.torus import Torus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["demo", "matvec", "cg"])
    parser.add_argument("--rows", type=int, default=7)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()
    world = MPI.COMM_WORLD
    if min(args.rows, args.cols) <= 0:
        parser.error("Размеры должны быть положительными")
    A = truth = b = None
    if world.rank == 0:
        A = np.random.default_rng(42).normal(size=(args.rows, args.cols))
        truth = np.arange(1.0, args.cols + 1)
        b = A @ truth
    try:
        grid = Torus(A, world)
        try:
            if args.operation == "demo":
                unique = np.array([world.rank + 1.0])
                horizontal = grid.ring(unique, 1)
                full = grid.ring(horizontal, 0)
                expected = world.size * (world.size + 1) / 2
                np.testing.assert_allclose(full, [expected])
                record = dict(
                    world_rank=world.rank,
                    cart_rank=grid.cart.Get_rank(),
                    coords=[grid.i, grid.j],
                    up_down=grid.cart.Shift(0, 1),
                    left_right=grid.cart.Shift(1, 1),
                    row_sum=float(horizontal[0]),
                    total_sum=float(full[0]),
                )
                records = world.gather(record, root=0)
                if world.rank == 0:
                    print(json.dumps(records, ensure_ascii=False, indent=2))
            elif args.operation == "matvec":
                x = grid.broadcast(truth, grid.N)
                answer = grid.ax(x)
                reference = grid.broadcast(
                    A @ truth if world.rank == 0 else None, grid.M
                )
                np.testing.assert_allclose(answer, reference, rtol=1e-12, atol=1e-12)
                if world.rank == 0:
                    np.savetxt("Results_matvec.dat", answer)
                    print("Ax: проверка на всех процессах пройдена")
            else:
                b_all = grid.broadcast(b, grid.M)
                result = conjugate_gradient_method(grid, b_all, alpha=args.alpha)
                if world.rank == 0:
                    reference = (
                        np.linalg.solve(A.T @ A + args.alpha * np.eye(grid.N), A.T @ b)
                        if args.alpha
                        else np.linalg.lstsq(A, b, rcond=None)[0]
                    )
                    np.testing.assert_allclose(
                        result.x, reference, rtol=1e-7, atol=1e-8
                    )
                    if not result.converged:
                        raise ValueError(f"Нет сходимости: {result.stop_reason}")
                    np.savetxt("Results_cg.dat", result.x)
                    print(
                        f"CG: проверка пройдена; итераций {result.iterations}; время {result.kernel_seconds:.6f} с"
                    )
        finally:
            grid.free()
    except ValueError as exc:
        if world.rank == 0:
            print(f"Ошибка: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
