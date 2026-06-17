# algorithms/canonical_form.py

"""
Преобразование TT-тензора к левой и правой каноническим формам.
"""

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def left_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает новый TT-тензор в лево-канонической форме.
    """
    order = tt.order
    cores = [g.copy() for g in tt.cores]

    if order < 2:
        return TTTensor(cores)

    for idx in range(order - 1):
        current = cores[idx]
        left_rank, mode_size, right_rank = current.shape

        unfolded = current.reshape((left_rank * mode_size, right_rank))

        if left_rank * mode_size >= right_rank:
            orth, transfer = backend.qr(unfolded)
            updated_rank = right_rank
        else:
            left_vecs, sing_vals, right_vecs = backend.svd(
                unfolded,
                full_matrices=False
            )

            updated_rank = left_vecs.shape[1]
            orth = left_vecs
            transfer = _multiply_diag_matrix(
                sing_vals,
                right_vecs,
                updated_rank,
                backend
            )

        cores[idx] = orth.reshape(
            (left_rank, mode_size, updated_rank)
        )

        neighbour = cores[idx + 1]
        _, next_mode, next_rank = neighbour.shape

        neighbour_matrix = neighbour.reshape(
            (right_rank, next_mode * next_rank)
        )

        propagated = backend.matmul(
            transfer,
            neighbour_matrix
        )

        cores[idx + 1] = propagated.reshape(
            (updated_rank, next_mode, next_rank)
        )

    return TTTensor(cores)


def right_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает новый TT-тензор в право-канонической форме.
    """
    order = tt.order
    cores = [g.copy() for g in tt.cores]

    if order < 2:
        return TTTensor(cores)

    for idx in range(order - 1, 0, -1):
        current = cores[idx]
        left_rank, mode_size, right_rank = current.shape

        unfolded = current.reshape(
            (left_rank, mode_size * right_rank)
        )

        if mode_size * right_rank >= left_rank:
            unfolded_t = backend.transpose(unfolded)

            q_part, r_part = backend.qr(unfolded_t)

            transfer = backend.transpose(r_part)
            orth = backend.transpose(q_part)

            updated_rank = left_rank
        else:
            left_vecs, sing_vals, right_vecs = backend.svd(
                unfolded,
                full_matrices=False
            )

            updated_rank = right_vecs.shape[0]

            orth = right_vecs
            transfer = _multiply_columns_by_diag(
                left_vecs,
                sing_vals,
                backend
            )

        cores[idx] = orth.reshape(
            (updated_rank, mode_size, right_rank)
        )

        previous = cores[idx - 1]
        prev_left_rank, prev_mode, _ = previous.shape

        previous_matrix = previous.reshape(
            (prev_left_rank * prev_mode, left_rank)
        )

        propagated = backend.matmul(
            previous_matrix,
            transfer
        )

        cores[idx - 1] = propagated.reshape(
            (prev_left_rank, prev_mode, updated_rank)
        )

    return TTTensor(cores)


# ════════════════════════════════════════════════
# Служебные функции
# ════════════════════════════════════════════════

def _numerical_rank(
    S: DenseTensor,
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-12
) -> int:
    """
    Вычисляет числовой ранг по сингулярным значениям.
    """
    if S.shape[0] == 0:
        return 0

    limit = max(abs_tol, rel_tol * S.data[0])

    count = 0
    for sigma in S.data:
        if sigma <= limit:
            break
        count += 1

    return count


def _truncate_columns(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Оставляет первые rank столбцов матрицы.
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

    return DenseTensor((rows, rank), data=values)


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
    Оставляет первые rank элементов вектора.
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
    Вычисляет diag(diag_vec) @ matrix.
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


def _multiply_columns_by_diag(
    matrix: DenseTensor,
    diag_vec: DenseTensor,
    backend: BackendInterface
) -> DenseTensor:
    """
    Вычисляет matrix @ diag(diag_vec).
    """
    rows, cols = matrix.shape
    diag_size = diag_vec.shape[0]

    result = []

    for row in range(rows):
        base = row * cols

        for col in range(diag_size):
            result.append(
                matrix.data[base + col] * diag_vec.data[col]
            )

    return DenseTensor(
        (rows, diag_size),
        data=result
    )