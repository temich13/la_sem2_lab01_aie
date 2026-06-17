# algorithms/tt_round.py

"""
TT-округление
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface
from algorithms.canonical_form import right_canonicalize


def tt_round(
    tt: TTTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Выполняет TT-округление с ограничением рангов.
    """
    canonical_tt = right_canonicalize(tt, backend)

    order = canonical_tt.order
    if order < 2:
        return canonical_tt

    reference_norm = canonical_tt.cores[0].norm()

    threshold = (
        eps * reference_norm / math.sqrt(order - 1)
        if reference_norm > 1e-30
        else 0.0
    )

    cores = [core.copy() for core in canonical_tt.cores]

    for pos in range(order - 1):
        current_core = cores[pos]

        left_rank, mode_size, right_rank = current_core.shape

        unfolded = current_core.reshape(
            (left_rank * mode_size, right_rank)
        )

        left_vectors, singular_values, right_vectors = backend.svd(
            unfolded,
            full_matrices=False
        )

        reduced_rank = _compute_rank(
            singular_values,
            threshold,
            max_rank
        )

        left_vectors = _truncate_columns(
            left_vectors,
            reduced_rank,
            backend
        )

        singular_values = _truncate_vector(
            singular_values,
            reduced_rank,
            backend
        )

        right_vectors = _truncate_rows(
            right_vectors,
            reduced_rank,
            backend
        )

        cores[pos] = left_vectors.reshape(
            (left_rank, mode_size, reduced_rank)
        )

        transfer = _multiply_diag_matrix(
            singular_values,
            right_vectors,
            reduced_rank,
            backend
        )

        next_core = cores[pos + 1]
        _, next_mode, next_right = next_core.shape

        next_matrix = next_core.reshape(
            (right_rank, next_mode * next_right)
        )

        updated = backend.matmul(
            transfer,
            next_matrix
        )

        cores[pos + 1] = updated.reshape(
            (reduced_rank, next_mode, next_right)
        )

    return TTTensor(cores)


def _compute_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Определяет допустимый ранг после усечения.
    """
    size = S.shape[0]

    if size == 0:
        return 1

    effective_rank = size

    if delta > 0.0:
        discarded_energy = 0.0

        while effective_rank > 1:
            sigma = S.data[effective_rank - 1]
            candidate_energy = discarded_energy + sigma * sigma

            if candidate_energy > delta * delta:
                break

            discarded_energy = candidate_energy
            effective_rank -= 1

    if max_rank is not None:
        effective_rank = min(
            effective_rank,
            max_rank
        )

    return max(effective_rank, 1)


def _truncate_columns(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Оставляет первые rank столбцов.
    """
    rows, cols = matrix.shape

    if rank >= cols:
        return matrix.copy()

    values = []

    for row in range(rows):
        offset = row * cols
        values.extend(
            matrix.data[offset:offset + rank]
        )

    return DenseTensor(
        (rows, rank),
        data=values
    )


def _truncate_rows(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Оставляет первые rank строк.
    """
    rows, cols = matrix.shape

    if rank >= rows:
        return matrix.copy()

    return DenseTensor(
        (rank, cols),
        data=list(matrix.data[:rank * cols])
    )


def _truncate_vector(
    vector: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Усечение одномерного тензора.
    """
    length = vector.shape[0]

    if rank >= length:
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
    Вычисляет произведение diag(diag_vec) @ matrix.
    """
    _, cols = matrix.shape

    result = []

    for row in range(rank):
        factor = diag_vec.data[row]
        start = row * cols

        for col in range(cols):
            result.append(
                factor * matrix.data[start + col]
            )

    return DenseTensor(
        (rank, cols),
        data=result
    )
