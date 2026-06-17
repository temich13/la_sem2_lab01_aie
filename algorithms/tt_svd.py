# algorithms/tt_svd.py

"""
TT-SVD алгоритм: разложение плотного тензора в TT-формат
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def tt_svd(
    tensor: DenseTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Строит TT-разложение плотного тензора методом TT-SVD.
    """
    dims = tensor.shape
    order = tensor.ndim

    if order == 1:
        return TTTensor([
            tensor.reshape((1, dims[0], 1))
        ])

    norm_value = backend.norm(tensor)

    local_eps = (
        eps * norm_value / math.sqrt(order - 1)
        if norm_value > 1e-30
        else 0.0
    )

    ranks_left = 1
    remainder = tensor.copy()
    tt_cores = []

    for mode in range(order - 1):
        mode_size = dims[mode]

        tail_size = 1
        for dim in dims[mode + 1:]:
            tail_size *= dim

        matrix = remainder.reshape(
            (ranks_left * mode_size, tail_size)
        )

        U, S, Vt = backend.svd(
            matrix,
            full_matrices=False
        )

        rank = _compute_truncated_rank(
            S,
            local_eps,
            max_rank
        )

        U_cut = _truncate_columns(U, rank, backend)
        S_cut = _truncate_vector(S, rank, backend)
        Vt_cut = _truncate_rows(Vt, rank, backend)

        tt_cores.append(
            U_cut.reshape(
                (ranks_left, mode_size, rank)
            )
        )

        remainder = _multiply_diag_matrix(
            S_cut,
            Vt_cut,
            rank,
            backend
        )

        ranks_left = rank

    tt_cores.append(
        remainder.reshape(
            (ranks_left, dims[-1], 1)
        )
    )

    return TTTensor(tt_cores)


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _compute_truncated_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Выбор ранга после усечения сингулярных значений.
    """
    count = S.shape[0]

    if count == 0:
        return 1

    leading_sigma = S.data[0]
    threshold = max(
        1e-12,
        1e-8 * leading_sigma
    )

    effective_rank = 0

    for sigma in S.data:
        if sigma <= threshold:
            break
        effective_rank += 1

    if delta > 0.0 and effective_rank > 1:
        accumulated = 0.0

        while effective_rank > 1:
            sigma = S.data[effective_rank - 1]
            next_accumulated = accumulated + sigma * sigma

            if next_accumulated > delta * delta:
                break

            accumulated = next_accumulated
            effective_rank -= 1

    if max_rank is not None:
        effective_rank = min(
            effective_rank,
            max_rank
        )

    return max(1, effective_rank)


def _truncate_columns(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Оставляет только первые rank столбцов.
    """
    rows, cols = matrix.shape

    if rank >= cols:
        return matrix.copy()

    result = []

    for row in range(rows):
        offset = row * cols

        for col in range(rank):
            result.append(
                matrix.data[offset + col]
            )

    return DenseTensor(
        (rows, rank),
        data=result
    )


def _truncate_rows(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Оставляет первые rank строк матрицы.
    """
    rows, cols = matrix.shape

    if rank >= rows:
        return matrix.copy()

    data = list(
        matrix.data[: rank * cols]
    )

    return DenseTensor(
        (rank, cols),
        data=data
    )


def _truncate_vector(
    vector: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Усечение одномерного массива сингулярных значений.
    """
    size = vector.shape[0]

    if rank >= size:
        return vector.copy()

    return DenseTensor(
        (rank,),
        data=list(vector.data[:rank])
    )


def _multiply_diag_matrix(
    diag_vec: DenseTensor,
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Умножение диагональной матрицы на обычную:
        diag(diag_vec) @ matrix
    """
    _, width = matrix.shape

    values = []

    for row in range(rank):
        factor = diag_vec.data[row]
        base = row * width

        values.extend(
            factor * matrix.data[base + col]
            for col in range(width)
        )

    return DenseTensor(
        (rank, width),
        data=values
    )