def trapezoidal(f, a, b, n):
    """
    Метод трапеций.

    f — интегрируемая функция
    a — нижний предел интегрирования
    b — верхний предел интегрирования
    n — количество разбиений
    """

    if n <= 0:
        raise ValueError("Количество разбиений должно быть положительным.")

    h = (b - a) / n

    result = 0.5 * (f(a) + f(b))

    for i in range(1, n):
        x = a + i * h
        result += f(x)

    result *= h

    return result

if __name__ == "__main__":
    f = lambda x: x**2

    result = trapezoidal(f, 0, 2, 100)

    print("Результат:", round(result, 8))