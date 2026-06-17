# core/dense_tensor.py

"""Функции для работы с тензорами в стандартной плотной форме."""

from __future__ import annotations

import random
import math

from core.utils import (
    validate_shape,
    compute_size,
    compute_strides,
    multi_index_to_flat,
    flat_to_multi_index,
    check_shapes_match,
)


class DenseTensor:
    """
    Плотный тензор произвольного порядка.

    Атрибуты:
        shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        ndim:    порядок тензора (число мод)
        size:    общее число элементов
        data:    плоский список значений (row-major / C-order)
        strides: шаги для перевода мультииндекса в плоский индекс
    """

    __slots__ = ('shape', 'ndim', 'size', 'data', 'strides')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(
        self,
        shape: tuple[int, ...] | list[int],
        data: list[float] | None = None,
        fill: float = 0.0
    ) -> None:
        """
        Создаёт тензор заданной формы.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            data:  плоский список значений (если None — заполняется fill)
            fill:  значение для заполнения (по умолчанию 0.0)
        """
        self.shape = validate_shape(shape)
        self.ndim = len(self.shape)
        self.size = compute_size(self.shape)
        self.strides = compute_strides(self.shape)

        if data is None:
            self.data = [float(fill)] * self.size
        else:
            if len(data) != self.size:
                raise ValueError(
                    f"Размер данных {len(data)} "
                    f"не соответствует размеру тензора {self.size}"
                )

            self.data = [float(x) for x in data]

    @staticmethod
    def zeros(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный нулями.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=0.0)

    @staticmethod
    def ones(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный единицами.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=1.0)

    @staticmethod
    def random(
        shape: tuple[int, ...] | list[int],
        low: int = -5,
        high: int = 5,
        integer: bool = True,
        seed: int | None = None
    ) -> DenseTensor:
        """
        Возвращает тензор со случайными значениями.

        Args:
            shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            low:     нижняя граница значений тензора
            high:    верхняя граница значений тензора
            integer: True — целые числа, False — вещественные
            seed:    seed для воспроизводимости (None — без фиксации)

        NB: эта функция не тестируется, ее можно использовать для отладки
        """
        shape = validate_shape(shape)
        size = compute_size(shape)

        rng = random.Random(seed) if seed is not None else random

        if integer:
            data = [
                float(rng.randint(int(low), int(high)))
                for _ in range(size)
            ]
        else:
            data = [
                rng.uniform(low, high)
                for _ in range(size)
            ]

        return DenseTensor(shape, data=data)

    @staticmethod
    def from_nested_list(nested: list) -> DenseTensor:
        """
        Создаёт тензор из вложенного списка Python.
        Автоматически определяет shape.

        Args:
            nested: список
        """

        def get_shape(obj):
            if not isinstance(obj, (list, tuple)):
                return ()

            if len(obj) == 0:
                return (0,)

            return (len(obj),) + get_shape(obj[0])

        def flatten(obj, result):
            if not isinstance(obj, (list, tuple)):
                result.append(float(obj))
                return

            for item in obj:
                flatten(item, result)

        shape = get_shape(nested)

        data = []
        flatten(nested, data)

        return DenseTensor(shape, data=data)

    # ────────────────────────────────────────────
    # Индексация
    # ────────────────────────────────────────────

    def _validate_index(
        self,
        multi_index: tuple[int, ...] | int
    ) -> tuple[int, ...]:
        """
        Возвращает нормализованный мультииндекс в виде кортежа.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1})
                         или целое число
        """
        if isinstance(multi_index, int):
            index = (multi_index,)
        else:
            index = tuple(multi_index)

        if len(index) != self.ndim:
            raise IndexError(
                f"Ожидается {self.ndim} индексов, "
                f"получено {len(index)}"
            )

        for axis, value in enumerate(index):
            if value < 0 or value >= self.shape[axis]:
                raise IndexError(
                    f"Индекс {value} вне диапазона "
                    f"[0, {self.shape[axis]}) по моде {axis}"
                )

        return index

    def __getitem__(self, multi_index: tuple[int, ...] | int) -> float:
        """
        Возвращает значение элемента по заданному мультииндексу.
        """
        index = self._validate_index(multi_index)
        flat = multi_index_to_flat(index, self.strides)
        return self.data[flat]

    def __setitem__(
        self,
        multi_index: tuple[int, ...] | int,
        value: float
    ) -> None:
        """
        Устанавливает новое значение элемента по заданному мультииндексу.
        """
        index = self._validate_index(multi_index)
        flat = multi_index_to_flat(index, self.strides)
        self.data[flat] = float(value)

    # ────────────────────────────────────────────
    # Преобразования формы
    # ────────────────────────────────────────────

    def reshape(
        self,
        new_shape: tuple[int, ...] | list[int]
    ) -> DenseTensor:
        """
        Возвращает новый объект тензора с новой формой.
        """
        new_shape = validate_shape(new_shape)

        if compute_size(new_shape) != self.size:
            raise ValueError(
                f"Невозможно выполнить reshape "
                f"{self.shape} -> {new_shape}"
            )

        return DenseTensor(
            new_shape,
            data=self.data[:]
        )

    def unfolding(self, mode: int) -> DenseTensor:
        """
        Возвращает матрицу — развертку тензора по моде n.
        """
        if mode < 0 or mode >= self.ndim:
            raise ValueError(
                f"Некорректная мода {mode}"
            )

        rows = self.shape[mode]

        other_shape = tuple(
            self.shape[i]
            for i in range(self.ndim)
            if i != mode
        )

        cols = compute_size(other_shape)

        result = DenseTensor((rows, cols))

        other_strides = compute_strides(other_shape)

        for flat in range(self.size):
            multi = flat_to_multi_index(flat, self.shape)

            row = multi[mode]

            col_index = tuple(
                multi[i]
                for i in range(self.ndim)
                if i != mode
            )

            col = (
                multi_index_to_flat(col_index, other_strides)
                if len(other_shape) > 0
                else 0
            )

            result.data[row * cols + col] = self.data[flat]

        return result

    def left_unfolding(self, k: int) -> DenseTensor:
        """
        Возвращает матрицу — левую развертку для TT-SVD.
        """
        if k < 0 or k >= self.ndim - 1:
            raise ValueError(
                f"Некорректный индекс разбиения {k}"
            )

        rows = 1
        for i in range(k + 1):
            rows *= self.shape[i]

        cols = self.size // rows

        return self.reshape((rows, cols))

    # ────────────────────────────────────────────
    # Копирование
    # ────────────────────────────────────────────

    def copy(self) -> DenseTensor:
        """Возвращает глубокую копию тензора."""
        return DenseTensor(
            self.shape,
            data=self.data[:]
        )

    # ────────────────────────────────────────────
    # Арифметика
    # ────────────────────────────────────────────

    def norm(self) -> float:
        """Возвращает Фробениусову норму тензора."""
        s = 0.0

        for value in self.data:
            s += value * value

        return math.sqrt(s)

    def __add__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает результат поэлементного сложения.
        """
        check_shapes_match(
            self.shape,
            other.shape
        )

        return DenseTensor(
            self.shape,
            data=[
                a + b
                for a, b in zip(self.data, other.data)
            ]
        )

    def __sub__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает результат поэлементного вычитания.
        """
        check_shapes_match(
            self.shape,
            other.shape
        )

        return DenseTensor(
            self.shape,
            data=[
                a - b
                for a, b in zip(self.data, other.data)
            ]
        )

    def __mul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает результат умножения тензора на скаляр.
        """
        scalar = float(scalar)

        return DenseTensor(
            self.shape,
            data=[
                scalar * value
                for value in self.data
            ]
        )

    def __rmul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает результат scalar * tensor.
        """
        return self.__mul__(scalar)

    def __neg__(self) -> DenseTensor:
        """Возвращает -tensor."""
        return self.__mul__(-1.0)

    # ────────────────────────────────────────────
    # Сравнение и отладка
    # ────────────────────────────────────────────

    def allclose(
        self,
        other: DenseTensor,
        atol: float = 1e-8,
        rtol: float = 1e-5
    ) -> bool:
        """
        Возвращает True, если тензоры равны с заданной точностью.
        """
        if self.shape != other.shape:
            return False

        for a, b in zip(self.data, other.data):
            if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
                return False

        return True

    def to_nested_list(self) -> list:
        """Возвращает тензор в формате вложенного списка."""

        if self.ndim == 0:
            return self.data[0]

        def build(offset: int, dim: int):
            if dim == self.ndim - 1:
                return [
                    self.data[
                        offset + i * self.strides[dim]
                    ]
                    for i in range(self.shape[dim])
                ]

            return [
                build(
                    offset + i * self.strides[dim],
                    dim + 1
                )
                for i in range(self.shape[dim])
            ]

        return build(0, 0)

    def __repr__(self) -> str:
        """
        Возвращает строковое представление тензора для отладки.
        """
        return (
            f"DenseTensor("
            f"shape={self.shape}, "
            f"size={self.size})"
        )

    def __str__(self) -> str:
        """Возвращает строковое представление тензора для отладки."""
        return self.__repr__()