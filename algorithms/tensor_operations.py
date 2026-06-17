# algorithms/tensor_operations.py

"""
Базовые операции с TT-тензорами.

Все операции работают напрямую с TT-ядрами,
не восстанавливая полный тензор.

Содержит:
    - tt_add:         поэлементное сложение
    - tt_scalar_mul:  умножение на скаляр
    - tt_hadamard:    поэлементное произведение (Адамар)
    - tt_dot:         скалярное произведение <A, B>
    - tt_norm:        Фробениусова норма
    - tt_diff_norm:   ||A - B||_F без восстановления полных тензоров

Все операции через backend.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


Number = int | float


def tt_add(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Поэлементная сумма двух TT-тензоров.
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы не совпадают: {tt1.shape} и {tt2.shape}"
        )

    order = tt1.order

    if order == 1:
        left_core = tt1.cores[0]
        right_core = tt2.cores[0]

        merged = [
            a + b
            for a, b in zip(left_core.data, right_core.data)
        ]

        return TTTensor([
            DenseTensor((1, tt1.shape[0], 1), data=merged)
        ])

    result_cores = []

    for core_idx in range(order):
        first = tt1.cores[core_idx]
        second = tt2.cores[core_idx]

        r1_l, mode_size, r1_r = first.shape
        r2_l, _, r2_r = second.shape

        if core_idx == 0:
            combined_rank = r1_r + r2_r
            values = [0.0] * (mode_size * combined_rank)

            for mode in range(mode_size):
                dst_offset = mode * combined_rank

                src_a = mode * r1_r
                src_b = mode * r2_r

                values[
                    dst_offset:dst_offset + r1_r
                ] = first.data[src_a:src_a + r1_r]

                values[
                    dst_offset + r1_r:dst_offset + combined_rank
                ] = second.data[src_b:src_b + r2_r]

            result_cores.append(
                DenseTensor((1, mode_size, combined_rank), data=values)
            )

        elif core_idx == order - 1:
            combined_rank = r1_l + r2_l
            values = [0.0] * (combined_rank * mode_size)

            top_size = r1_l * mode_size

            values[:top_size] = first.data[:]
            values[top_size:] = second.data[:]

            result_cores.append(
                DenseTensor((combined_rank, mode_size, 1), data=values)
            )

        else:
            left_rank = r1_l + r2_l
            right_rank = r1_r + r2_r

            values = [0.0] * (
                left_rank * mode_size * right_rank
            )

            new_layer = mode_size * right_rank
            old_layer_a = mode_size * r1_r
            old_layer_b = mode_size * r2_r

            for left_idx in range(r1_l):
                for mode in range(mode_size):
                    dst = (
                        left_idx * new_layer
                        + mode * right_rank
                    )

                    src = (
                        left_idx * old_layer_a
                        + mode * r1_r
                    )

                    values[dst:dst + r1_r] = (
                        first.data[src:src + r1_r]
                    )

            for left_idx in range(r2_l):
                for mode in range(mode_size):
                    dst = (
                        (left_idx + r1_l) * new_layer
                        + mode * right_rank
                        + r1_r
                    )

                    src = (
                        left_idx * old_layer_b
                        + mode * r2_r
                    )

                    values[dst:dst + r2_r] = (
                        second.data[src:src + r2_r]
                    )

            result_cores.append(
                DenseTensor(
                    (left_rank, mode_size, right_rank),
                    data=values
                )
            )

    return TTTensor(result_cores)



def tt_scalar_mul(
    tt: TTTensor,
    alpha: Number,
    backend: BackendInterface
) -> TTTensor:
    """
    Умножение TT-тензора на скаляр.
    Масштабируется только первое ядро.
    """
    cores = [g.copy() for g in tt.cores]

    scaled_first = backend.scale(cores[0], alpha)
    cores[0] = scaled_first

    return TTTensor(cores)


def tt_hadamard(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Поэлементное произведение двух TT-тензоров.
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы не совпадают: {tt1.shape} и {tt2.shape}"
        )

    result = []

    for core_a, core_b in zip(tt1.cores, tt2.cores):
        ra_l, mode_size, ra_r = core_a.shape
        rb_l, _, rb_r = core_b.shape

        left_rank = ra_l * rb_l
        right_rank = ra_r * rb_r

        values = [0.0] * (
            left_rank * mode_size * right_rank
        )

        block_size = mode_size * right_rank

        for left_a in range(ra_l):
            for left_b in range(rb_l):
                merged_left = left_a * rb_l + left_b

                for mode in range(mode_size):
                    dst_base = (
                        merged_left * block_size
                        + mode * right_rank
                    )

                    src_a = (
                        left_a * mode_size * ra_r
                        + mode * ra_r
                    )

                    src_b = (
                        left_b * mode_size * rb_r
                        + mode * rb_r
                    )

                    for right_a in range(ra_r):
                        val_a = core_a.data[src_a + right_a]

                        row_offset = (
                            dst_base
                            + right_a * rb_r
                        )

                        for right_b in range(rb_r):
                            values[row_offset + right_b] = (
                                val_a
                                * core_b.data[src_b + right_b]
                            )

        result.append(
            DenseTensor(
                (left_rank, mode_size, right_rank),
                data=values
            )
        )

    return TTTensor(result)



def tt_dot(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> Number:
    """
    Скалярное произведение двух TT-тензоров.
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы не совпадают: {tt1.shape} и {tt2.shape}"
        )

    contraction = [1.0]

    for core_a, core_b in zip(tt1.cores, tt2.cores):
        ra_l, mode_size, ra_r = core_a.shape
        rb_l, _, rb_r = core_b.shape

        next_contraction = [0.0] * (ra_r * rb_r)

        layer_a = mode_size * ra_r
        layer_b = mode_size * rb_r

        for left_a in range(ra_l):
            for left_b in range(rb_l):
                current = contraction[left_a * rb_l + left_b]

                if current == 0.0:
                    continue

                for mode in range(mode_size):
                    offset_a = (
                        left_a * layer_a
                        + mode * ra_r
                    )

                    offset_b = (
                        left_b * layer_b
                        + mode * rb_r
                    )

                    for right_a in range(ra_r):
                        contribution = (
                            current
                            * core_a.data[offset_a + right_a]
                        )

                        if contribution == 0.0:
                            continue

                        target = right_a * rb_r

                        for right_b in range(rb_r):
                            next_contraction[target + right_b] += (
                                contribution
                                * core_b.data[offset_b + right_b]
                            )

        contraction = next_contraction

    return contraction[0]


def tt_norm(
    tt: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Вычисляет Фробениусову норму TT-тензора.
    """
    squared_norm = tt_dot(tt, tt, backend)

    return math.sqrt(
        squared_norm if squared_norm > 0.0 else 0.0
    )


def tt_diff_norm(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Возвращает ||tt1 - tt2||_F без восстановления полного тензора.
    """
    norm_tt1_sq = tt_dot(tt1, tt1, backend)
    norm_tt2_sq = tt_dot(tt2, tt2, backend)
    cross_term = tt_dot(tt1, tt2, backend)

    distance_sq = (
        norm_tt1_sq
        + norm_tt2_sq
        - 2.0 * cross_term
    )

    return math.sqrt(
        distance_sq if distance_sq > 0.0 else 0.0
    )
