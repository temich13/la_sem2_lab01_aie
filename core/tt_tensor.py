# core/tt_tensor.py

"""
Тензор в TT-формате (Tensor Train).

TT-тензор порядка d с shape (n_0, n_1, ..., n_{d-1}) хранится как
список d ядер (cores), где k-е ядро — это 3D DenseTensor с shape:

    (r_k, n_k, r_{k+1})

Граничные условия:
    r_0 = r_d = 1

TT-ранги:

    (r_0, r_1, ..., r_d) = (1, r_1, ..., r_{d-1}, 1)
"""

from __future__ import annotations

import random

from core.dense_tensor import DenseTensor
from core.linalg import matmul
from core.utils import compute_size, validate_shape


class TTTensor:
    """
    Тензор в TT-формате.

    Атрибуты:
        cores: список TT-ядер
        order: порядок тензора
        shape: размеры мод
        ranks: TT-ранги
    """

    __slots__ = ("cores", "order", "shape", "ranks")

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(
            self,
            cores: list[DenseTensor]
    ) -> None:
        """
        Создаёт TT-тензор из списка ядер.

        Args:
            cores: список DenseTensor с формой
                   (r_k, n_k, r_{k+1})
        """
        if not isinstance(cores, (list, tuple)):
            raise TypeError(
                f"cores должен быть list или tuple, "
                f"получено {type(cores).__name__}"
            )

        if len(cores) == 0:
            raise ValueError(
                "TT-тензор должен содержать хотя бы одно ядро"
            )

        for k, core in enumerate(cores):
            if not isinstance(core, DenseTensor):
                raise TypeError(
                    f"Ядро {k} должно быть DenseTensor, "
                    f"получено {type(core).__name__}"
                )

            if core.ndim != 3:
                raise ValueError(
                    f"Ядро {k} должно иметь ndim=3, "
                    f"получено {core.ndim}"
                )

        if cores[0].shape[0] != 1:
            raise ValueError(
                f"Левый граничный ранг должен быть 1, "
                f"получено {cores[0].shape[0]}"
            )

        if cores[-1].shape[2] != 1:
            raise ValueError(
                f"Правый граничный ранг должен быть 1, "
                f"получено {cores[-1].shape[2]}"
            )

        for k in range(len(cores) - 1):
            if cores[k].shape[2] != cores[k + 1].shape[0]:
                raise ValueError(
                    f"Несовместимые ранги ядер {k} и {k + 1}: "
                    f"{cores[k].shape[2]} != "
                    f"{cores[k + 1].shape[0]}"
                )

        self.cores = list(cores)
        self.order = len(cores)
        self.shape = tuple(core.shape[1] for core in cores)
        self.ranks = (
            cores[0].shape[0],
            *[core.shape[2] for core in cores]
        )

    @staticmethod
    def random(
            shape: tuple[int, ...] | list[int],
            ranks: tuple[int, ...] | list[int],
            seed: int | None = None
    ) -> "TTTensor":
        """
        Создаёт случайный TT-тензор.

        Args:
            shape: размеры мод
            ranks: TT-ранги либо внутренние ранги
            seed:  seed для воспроизводимости

        NB: функция используется только для отладки.
        """
        shape = validate_shape(shape)
        d = len(shape)

        ranks = list(ranks)

        if len(ranks) == d - 1:
            ranks = [1] + ranks + [1]

        if len(ranks) != d + 1:
            raise ValueError(
                f"Ожидается {d + 1} рангов или "
                f"{d - 1} внутренних, "
                f"получено {len(ranks)}"
            )

        if ranks[0] != 1 or ranks[-1] != 1:
            raise ValueError(
                "Граничные ранги должны быть равны 1"
            )

        rng = random.Random(seed) if seed is not None else random

        cores: list[DenseTensor] = []

        for k in range(d):
            r_prev = ranks[k]
            n_k = shape[k]
            r_next = ranks[k + 1]

            size = r_prev * n_k * r_next

            data = [
                rng.uniform(-1.0, 1.0)
                for _ in range(size)
            ]

            cores.append(
                DenseTensor(
                    (r_prev, n_k, r_next),
                    data=data
                )
            )

        return TTTensor(cores)

    # ────────────────────────────────────────────
    # Доступ к элементам
    # ────────────────────────────────────────────

    def get_element(
            self,
            indices: tuple[int, ...] | list[int]
    ) -> float:
        """
        Возвращает элемент TT-тензора.

        Args:
            indices: мультииндекс длины order
        """
        idx = tuple(indices)

        if len(idx) != self.order:
            raise IndexError(
                f"Ожидается {self.order} индексов, "
                f"получено {len(idx)}"
            )

        core0 = self.cores[0]

        _, n0, r1 = core0.shape

        i0 = idx[0]

        if i0 < 0 or i0 >= n0:
            raise IndexError(
                f"Индекс {i0} вне диапазона "
                f"[0, {n0}) по моде 0"
            )

        vec = [
            core0.data[i0 * r1 + j]
            for j in range(r1)
        ]

        for k in range(1, self.order):
            core = self.cores[k]

            r_prev, n_k, r_next = core.shape
            ik = idx[k]

            if ik < 0 or ik >= n_k:
                raise IndexError(
                    f"Индекс {ik} вне диапазона "
                    f"[0, {n_k}) по моде {k}"
                )

            new_vec = [0.0] * r_next

            base = ik * r_next
            stride_p = n_k * r_next

            for j in range(r_next):
                value = 0.0

                for p in range(r_prev):
                    value += (
                        vec[p]
                        * core.data[
                            p * stride_p + base + j
                        ]
                    )

                new_vec[j] = value

            vec = new_vec

        return vec[0]

    # ────────────────────────────────────────────
    # Восстановление полного тензора
    # ────────────────────────────────────────────

    def full(self) -> DenseTensor:
        """
        Возвращает полный DenseTensor.
        """
        core0 = self.cores[0]

        _, n0, r1 = core0.shape

        result = DenseTensor(
            (n0, r1),
            data=core0.data[:]
        )

        for core in self.cores[1:]:
            r_prev, n_k, r_next = core.shape

            core_matrix = core.reshape(
                (r_prev, n_k * r_next)
            )

            result = matmul(result, core_matrix)

            result = result.reshape(
                (result.size // r_next, r_next)
            )

        return result.reshape(self.shape)

    # ────────────────────────────────────────────
    # Информация и отладка
    # ────────────────────────────────────────────

    def core_sizes(self) -> list[tuple[int, ...]]:
        """
        Возвращает размеры всех ядер.
        """
        return [core.shape for core in self.cores]

    def total_storage(self) -> int:
        """
        Возвращает общее число элементов
        во всех TT-ядрах.
        """
        return sum(core.size for core in self.cores)

    def compression_ratio(self) -> float:
        """
        Возвращает коэффициент сжатия.

        full_size / tt_storage
        """
        storage = self.total_storage()

        if storage == 0:
            return 0.0

        return compute_size(self.shape) / storage

    def copy(self) -> "TTTensor":
        """
        Возвращает глубокую копию.
        """
        return TTTensor(
            [core.copy() for core in self.cores]
        )

    def __repr__(self) -> str:
        """
        Строковое представление для отладки.
        """
        lines = [
            "TTTensor(",
            f" order={self.order},",
            f" shape={self.shape},",
            f" ranks={self.ranks},",
            f" cores={self.core_sizes()},",
            f" total_storage={self.total_storage()},",
            ")"
        ]

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.__repr__()