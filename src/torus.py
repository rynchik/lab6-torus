"""Блочная матрица на торе. Кольцевые суммы и сборки через Sendrecv_replace."""

from math import isqrt

import numpy as np
from mpi4py import MPI

from .previous.common import on_root, partition


class Torus:
    def __init__(self, A=None, comm=MPI.COMM_WORLD):
        self.world = comm
        self.q = isqrt(comm.size)
        if self.q * self.q != comm.size:
            raise ValueError("Нужно квадратное число процессов: 1, 4, 9, 16...")

        def validate():
            value = np.asarray(A, dtype=np.float64)
            if value.ndim != 2 or min(value.shape) <= 0 or not np.isfinite(value).all():
                raise ValueError("Нужна конечная непустая матрица M x N")
            if value.size > np.iinfo(np.int32).max:
                raise ValueError("Для текущей раздачи требуется M*N <= 2^31-1")
            return np.ascontiguousarray(value)

        A = on_root(comm, validate)
        self.cart = comm.Create_cart(
            (self.q, self.q), periods=(True, True), reorder=True
        )
        self.i, self.j = self.cart.Get_coords(self.cart.Get_rank())
        world_group, cart_group = comm.Get_group(), self.cart.Get_group()
        self.root = world_group.Translate_ranks([0], cart_group)[0]
        world_group.Free()
        cart_group.Free()

        self.neighbours = (self.cart.Shift(0, 1), self.cart.Shift(1, 1))
        dims = np.array(A.shape if comm.rank == 0 else [0, 0], dtype=np.int64)
        self.cart.Bcast(dims, root=self.root)
        self.M, self.N = map(int, dims)
        self.mc, self.md = partition(self.M, self.q)
        self.nc, self.nd = partition(self.N, self.q)
        counts = np.empty(comm.size, dtype=np.int32)
        blocks = []
        for rank in range(comm.size):
            i, j = self.cart.Get_coords(rank)
            counts[rank] = self.mc[i] * self.nc[j]
            if comm.rank == 0:
                blocks.append(
                    A[
                        self.md[i] : self.md[i] + self.mc[i],
                        self.nd[j] : self.nd[j] + self.nc[j],
                    ].ravel()
                )
        offsets = np.zeros(comm.size, dtype=np.int32)
        offsets[1:] = np.cumsum(counts[:-1])
        self.A = np.empty((int(self.mc[self.i]), int(self.nc[self.j])))
        packed = np.concatenate(blocks) if comm.rank == 0 else None
        self.cart.Scatterv(
            [packed, counts, offsets, MPI.DOUBLE] if comm.rank == 0 else None,
            self.A,
            root=self.root,
        )
        self.exchange_seconds = 0.0
        self.sent_bytes = 0
        self.exchange_calls = 0

    def shift(self, packet, direction):
        source, destination = self.neighbours[direction]
        start = MPI.Wtime()
        self.cart.Sendrecv_replace(
            packet,
            dest=destination,
            source=source,
            sendtag=10 + direction,
            recvtag=10 + direction,
        )
        self.exchange_seconds += MPI.Wtime() - start
        self.sent_bytes += packet.nbytes
        self.exchange_calls += 1

    def ring(self, value, direction, maximum=False):
        packet = np.ascontiguousarray(value, dtype=np.float64).copy()
        coordinate = self.i if direction == 0 else self.j
        received = np.empty((self.q, packet.size))
        received[coordinate] = packet
        # Передаётся исходный пакет, а не накопленная сумма.
        for step in range(1, self.q):
            self.shift(packet, direction)
            received[(coordinate - step) % self.q] = packet
        # Одинаковый порядок сложения сохраняет идентичность копий CG.
        if maximum:
            return np.max(received, axis=0)
        return np.sum(received, axis=0)

    def all_sum(self, value, maximum=False):
        return self.ring(self.ring(value, 1, maximum), 0, maximum)

    def assemble(self, block, direction, counts, offsets):
        coordinate = self.i if direction == 0 else self.j
        packet = np.zeros(int(max(counts)))
        packet[: len(block)] = block
        result = np.empty(int(sum(counts)))
        for step in range(self.q):
            owner = (coordinate - step) % self.q
            first, count = int(offsets[owner]), int(counts[owner])
            result[first : first + count] = packet[:count]
            if step + 1 < self.q:
                self.shift(packet, direction)
        return result

    def ax(self, x):
        part = x[self.nd[self.j] : self.nd[self.j] + self.nc[self.j]]
        row_result = self.ring(self.A @ part, 1)
        return self.assemble(row_result, 0, self.mc, self.md)

    def atx(self, y):
        part = y[self.md[self.i] : self.md[self.i] + self.mc[self.i]]
        column_result = self.ring(self.A.T @ part, 0)
        return self.assemble(column_result, 1, self.nc, self.nd)

    def dot(self, a, b):
        first, count = int(self.nd[self.j]), int(self.nc[self.j])
        contribution = (
            float(a[first : first + count] @ b[first : first + count])
            if self.i == 0
            else 0.0
        )
        return float(self.all_sum(np.array([contribution]))[0])

    def broadcast(self, vector, length):
        def validate():
            v = np.ascontiguousarray(vector, dtype=np.float64)
            if v.shape != (length,) or not np.isfinite(v).all():
                raise ValueError(f"Нужен конечный вектор длины {length}")
            return v

        vector = on_root(self.world, validate)
        if self.world.rank != 0:
            vector = np.empty(length)
        self.cart.Bcast(vector, root=self.root)
        return vector

    def free(self):
        self.cart.Free()
