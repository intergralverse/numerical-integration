def simpson(f, a, b, n):
    """
    Метод Симпсона.

    f — интегрируемая функция
    a — нижний предел интегрирования
    b — верхний предел интегрирования
    n — количество разбиений (обязательно чётное)
    """

    if n <= 0:
        raise ValueError("Количество разбиений должно быть положительным.")

    if n % 2 != 0:
        raise ValueError("Для метода Симпсона количество разбиений должно быть чётным.")

    h = (b - a) / n

    result = f(a) + f(b)

    for i in range(1, n):
        x = a + i * h

        if i % 2 == 0:
            result += 2 * f(x)
        else:
            result += 4 * f(x)

    result *= h / 3

    return result

if __name__ == "__main__":
    f = lambda x: x**2

    result = simpson(f, 0, 2, 100)

    print("Результат:", round(result, 8))