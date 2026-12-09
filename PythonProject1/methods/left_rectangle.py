def left_rectangle(f, a, b, n):
    """
    Метод левых прямоугольников.

    f — интегрируемая функция
    a — нижний предел интегрирования
    b — верхний предел интегрирования
    n — количество разбиений
    """

    if n <= 0:
        raise ValueError("Количество разбиений должно быть положительным.")

    h = (b - a) / n

    result = 0

    for i in range(n):
        x = a + i * h
        result += f(x)

    result *= h

    return result

if __name__ == "__main__":
    f = lambda x: x**2

    result = left_rectangle(f, 0, 2, 100)

    print("Результат:", round(result, 8))