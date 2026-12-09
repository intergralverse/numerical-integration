import random

def monte_carlo(f, a, b, n, seed=None):
    """
    Метод Монте-Карло.

    f — интегрируемая функция
    a — нижний предел интегрирования
    b — верхний предел интегрирования
    n — количество случайных точек
    seed — начальное значение генератора случайных чисел
    """

    if n <= 0:
        raise ValueError("Количество точек должно быть положительным.")

    if seed is not None:
        random.seed(seed)

    total = 0

    for i in range(n):
        x = random.uniform(a, b)
        total += f(x)

    result = (b - a) * total / n

    return result

if __name__ == "__main__":
    f = lambda x: x**2

    result = monte_carlo(f, 0, 2, 100000, seed=42)

    print("Результат:", round(result, 8))