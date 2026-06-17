# core/utils.py

"""Вспомогательные утилиты для работы с тензорными структурами."""


def validate_shape(shape: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """
    Проверяет корректность формы и приводит её к неизменяемому виду (tuple).

    Убеждается, что все элементы — положительные целые числа.

    Args:
        shape: список или кортеж размерностей

    Returns:
        tuple[int, ...]: нормализованная форма

    Raises:
        TypeError: если передан не list и не tuple
        ValueError: если элементы не являются положительными int
    """
    if not isinstance(shape, (list, tuple)):
        raise TypeError(
            f"Ожидался list или tuple, получено {type(shape).__name__}"
        )

    normalized: list[int] = []
    for value in shape:
        if type(value) is bool or not isinstance(value, int):
            raise ValueError(f"Недопустимое значение в shape: {value!r}")
        if value <= 0:
            raise ValueError(f"Размер должен быть > 0, получено {value}")
        normalized.append(value)

    return tuple(normalized)


def compute_size(shape: tuple[int, ...]) -> int:
    """
    Вычисляет общее количество элементов тензора.

    Args:
        shape: размерности тензора
    """
    total = 1
    for dim in shape:
        total *= dim
    return total


def compute_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    Вычисляет шаги (strides) для перехода по многомерному массиву.

    Args:
        shape: форма тензора
    """
    rank = len(shape)
    if rank == 0:
        return ()

    strides = [1] * rank

    for i in range(rank - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    return tuple(strides)


def multi_index_to_flat(
    multi_index: tuple[int, ...],
    strides: tuple[int, ...]
) -> int:
    """
    Переводит многомерный индекс в линейный.

    Args:
        multi_index: координаты элемента
        strides: шаги по каждой оси
    """
    position = 0
    for coord, step in zip(multi_index, strides):
        position += coord * step
    return position


def flat_to_multi_index(
    flat_index: int,
    shape: tuple[int, ...]
) -> tuple[int, ...]:
    """
    Преобразует линейный индекс в многомерный.

    Args:
        flat_index: индекс в плоском массиве
        shape: форма тензора
    """
    dims = len(shape)
    coords = [0] * dims

    remainder = flat_index

    for i in range(dims - 1, -1, -1):
        coords[i] = remainder % shape[i]
        remainder //= shape[i]

    return tuple(coords)


def check_shapes_match(
    shape1: tuple[int, ...],
    shape2: tuple[int, ...]
) -> None:
    """
    Проверяет равенство форм двух тензоров.

    Args:
        shape1: первая форма
        shape2: вторая форма

    Raises:
        ValueError: если формы различаются
    """
    if shape1 != shape2:
        raise ValueError(
            f"Несовместимые формы: {shape1} != {shape2}"
        )
