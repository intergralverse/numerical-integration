import streamlit as st
import math
import ast
import operator
import time
import pandas as pd
import sympy as sp
import altair as alt


from methods.left_rectangle import left_rectangle
from methods.right_rectangle import right_rectangle
from methods.midpoint import midpoint
from methods.trapezoidal import trapezoidal
from methods.simpson import simpson
from methods.monte_carlo import monte_carlo

st.set_page_config(
    page_title="Numerical Integration",
    page_icon="∫",
    layout="wide"
)

# ОФОРМЛЕНИЕ ПРИЛОЖЕНИЯ
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

h1, h2, h3 {
    color: #183153;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #183153;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 16px;
    color: #64748B;
    margin-bottom: 25px;
    line-height: 1.5;
}

.method-card {
    background-color: white;
    padding: 21px 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    margin-bottom: 14px;
    min-height: 135px;
}

.method-card h3 {
    color: #2563EB;
    font-size: 20px;
    font-weight: 700;
    margin-top: 0;
    margin-bottom: 5px;
    line-height: 1.4;
}

.method-en {
    color: #94A3B8;
    font-size: 12px;
    font-style: italic;
    margin-top: 0;
    margin-bottom: 13px;
    line-height: 1.4;
}

.description-ru {
    color: #475569;
    font-size: 14px;
    margin-bottom: 3px;
    line-height: 1.4;
}

.description-en {
    color: #A8B1BE;
    font-size: 11px !important;
    font-weight: 400;
    margin-top: 0;
    margin-bottom: 0;
    line-height: 1.3;
    font-style: italic;
}

.info-box {
    background-color: #E8F1FF;
    padding: 20px;
    border-radius: 14px;
    border-left: 5px solid #2563EB;
    color: #183153;
    line-height: 1.5;
}

.info-box p {
    margin-top: 3px;
    margin-bottom: 3px;
}

.info-box .english {
    color: #64748B;
    font-size: 13px;
    font-style: italic;
    margin-bottom: 14px;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
}

.feature-ru {
    font-size: 16px;
    color: #222222;
    margin-bottom: 2px;
}

.feature-en {
    font-size: 12px;
    color: #888888;
    margin-left: 14px;
    margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)

# БЕЗОПАСНЫЙ РАЗБОР МАТЕМАТИЧЕСКОЙ ФУНКЦИИ

FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "abs": abs
}

CONSTANTS = {
    "pi": math.pi,
    "e": math.e
}

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow
}

UNARY_OPERATIONS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg
}


def evaluate_expression(node, x):
    """Вычисляет выражение по разрешённым математическим операциям."""

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Недопустимое значение.")

    elif isinstance(node, ast.Name):
        if node.id == "x":
            return x
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise ValueError(f"Неизвестная переменная: {node.id}")

    elif isinstance(node, ast.BinOp):
        operation = OPERATIONS.get(type(node.op))

        if operation is None:
            raise ValueError("Недопустимая операция.")

        left = evaluate_expression(node.left, x)
        right = evaluate_expression(node.right, x)

        return operation(left, right)

    elif isinstance(node, ast.UnaryOp):
        operation = UNARY_OPERATIONS.get(type(node.op))

        if operation is None:
            raise ValueError("Недопустимая операция.")

        return operation(evaluate_expression(node.operand, x))

    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Недопустимый вызов функции.")

        function_name = node.func.id

        if function_name not in FUNCTIONS:
            raise ValueError(f"Неизвестная функция: {function_name}")

        if len(node.args) != 1 or node.keywords:
            raise ValueError("Функция должна иметь один аргумент.")

        argument = evaluate_expression(node.args[0], x)
        return FUNCTIONS[function_name](argument)

    raise ValueError("Недопустимое математическое выражение.")


def create_function(expression):
    """Создаёт числовую функцию из введённой строки."""

    tree = ast.parse(expression, mode="eval")

    def f(x):
        result = evaluate_expression(tree.body, x)

        if not math.isfinite(result):
            raise ValueError("Функция вернула бесконечное значение.")

        return result

    return f


# ПРЕОБРАЗОВАНИЕ ВЫРАЖЕНИЯ В SYMPY И ПОИСК ЭТАЛОНА

SYMPY_X = sp.Symbol("x", real=True)

SYMPY_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "sqrt": sp.sqrt,
    "log": sp.log,
    "log10": lambda value: sp.log(value, 10),
    "abs": sp.Abs
}


def ast_to_sympy(node):
    """
    Преобразует только разрешённые узлы AST в выражения SymPy.
    Это не позволяет передавать SymPy произвольный пользовательский код.
    """

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return sp.sympify(node.value)
        raise ValueError("Недопустимое числовое значение.")

    if isinstance(node, ast.Name):
        if node.id == "x":
            return SYMPY_X
        if node.id == "pi":
            return sp.pi
        if node.id == "e":
            return sp.E
        raise ValueError(f"Неизвестная переменная: {node.id}")

    if isinstance(node, ast.BinOp):
        left = ast_to_sympy(node.left)
        right = ast_to_sympy(node.right)

        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right

        raise ValueError("Недопустимая математическая операция.")

    if isinstance(node, ast.UnaryOp):
        value = ast_to_sympy(node.operand)

        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value

        raise ValueError("Недопустимая унарная операция.")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Недопустимый вызов функции.")

        function_name = node.func.id

        if function_name not in SYMPY_FUNCTIONS:
            raise ValueError(f"Функция {function_name} не поддерживается.")

        if len(node.args) != 1 or node.keywords:
            raise ValueError("Функция должна иметь один аргумент.")

        argument = ast_to_sympy(node.args[0])
        return SYMPY_FUNCTIONS[function_name](argument)

    raise ValueError("Не удалось преобразовать выражение для SymPy.")


def find_exact_integral(expression, a, b):
    """
    Пытается найти определённый интеграл аналитически.
    Возвращает число или None, если SymPy не смог получить конечный
    вещественный результат.
    """

    try:
        tree = ast.parse(expression, mode="eval")
        symbolic_function = ast_to_sympy(tree.body)

        exact_expression = sp.integrate(
            symbolic_function,
            (SYMPY_X, a, b)
        )

        if exact_expression.has(sp.Integral):
            return None

        numeric_value = sp.N(exact_expression)

        if numeric_value.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None

        if numeric_value.is_real is False:
            return None

        result = float(numeric_value)

        if not math.isfinite(result):
            return None

        return result

    except Exception:
        return None


# БОКОВОЕ МЕНЮ

st.sidebar.title("∫ Numerical Integration")
st.sidebar.caption("Численное интегрирование")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "НАВИГАЦИЯ / NAVIGATION",
    [
        "Главная / Home",
        "Теория / Theory",
        "Вычисление интеграла / Integral Calculation",
        "Сравнение методов / Method Comparison",
        "Анализ погрешностей / Error Analysis"

    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Учебно-исследовательский проект")
st.sidebar.caption("Educational Research Project")
st.sidebar.caption("Python | Streamlit")

# ГЛАВНАЯ СТРАНИЦА
if page == "Главная / Home":

    st.markdown(
        '<div class="main-title">∫ NUMERICAL INTEGRATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="subtitle">
        Платформа численного интегрирования
        <p style="margin: 2px 0 0 0; font-size: 13px;">
            <i>Numerical Integration Platform</i>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "## Методы численного интегрирования / Numerical Integration Methods"
    )

    methods = [
        (
            "01",
            "Левые прямоугольники",
            "Left Rectangle Rule",
            "Приближение площади по левым концам отрезков.",
            "Area approximation using left endpoints."
        ),
        (
            "02",
            "Правые прямоугольники",
            "Right Rectangle Rule",
            "Приближение площади по правым концам отрезков.",
            "Area approximation using right endpoints."
        ),
        (
            "03",
            "Средние прямоугольники",
            "Midpoint Rule",
            "Использование средних точек промежутков.",
            "Using the midpoints of subintervals."
        ),
        (
            "04",
            "Метод трапеций",
            "Trapezoidal Rule",
            "Замена участков кривой прямыми линиями.",
            "Approximating the curve with straight lines."
        ),
        (
            "05",
            "Метод Симпсона",
            "Simpson's Rule",
            "Приближение функции параболическими дугами.",
            "Approximating the function using parabolas."
        ),
        (
            "06",
            "Метод Монте-Карло",
            "Monte Carlo Method",
            "Статистическое приближение значения интеграла.",
            "Statistical approximation of the integral."
        )
    ]

    for row in range(3):
        columns = st.columns(2)

        for col in range(2):
            index = row * 2 + col
            number, ru, en, description_ru, description_en = methods[index]

            with columns[col]:
                card_html = f"""
                <div class="method-card">
                    <h3>{number} | {ru}</h3>
                    <p class="method-en">{en}</p>
                    <p class="description-ru">{description_ru}</p>
                    <p class="description-en">{description_en}</p>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)

    st.markdown("### ✨ Возможности платформы")

    features = [
        (
            "Вычисление интеграла шестью численными методами",
            "Calculation using six numerical methods"
        ),
        (
            "Сравнение полученных результатов и точности",
            "Comparison of results and accuracy"
        ),
        (
            "Исследование влияния числа разбиений на точность",
            "Studying the effect of the number of subdivisions on accuracy"
        ),
        (
            "Построение графиков и визуализация приближений",
            "Plotting graphs and visualizing approximations"
        ),
        (
            "Измерение времени выполнения каждого метода",
            "Measuring the execution time of each method"
        ),
        (
            "Автоматический поиск точного значения интеграла",
            "Automatic calculation of the exact integral value"
        )
    ]

    for ru, en in features:
        st.markdown(
            f"""
            <div style="margin-bottom: 12px;">
                <div class="feature-ru">• {ru}</div>
                <div class="feature-en">{en}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ВЫЧИСЛЕНИЕ ИНТЕГРАЛА
elif page == "Вычисление интеграла / Integral Calculation":

    st.title("∫ Вычисление интеграла")

    st.markdown(
        "Введите функцию, пределы интегрирования и параметры вычисления."
    )

    st.markdown(
        """
        **Примеры функций:**

        `x**2`, `sin(x)`, `cos(x)`, `exp(x)`, `sqrt(x)`, `log(x)`, `x**3 + 2*x`.

        **Правила записи:**

        Степень записывайте через `**`.

        Умножение записывайте через `*`. Например: `2*x`.

        **Важно:**

        `log(x)` определён только при x > 0.

        `sqrt(x)` определён при x >= 0.
        """
    )

    with st.container():

        st.subheader("1. Параметры интеграла")

        col1, col2 = st.columns(2)

        with col1:
            expression = st.text_input(
                "Функция f(x)",
                value="x**2"
            )

            a = st.number_input(
                "Нижний предел (a)",
                value=0.0
            )

        with col2:
            exact_value_input = st.text_input(
                "Точное значение вручную (необязательно)",
                value="",
                placeholder="Оставьте пустым для автоматического поиска"
            )

            b = st.number_input(
                "Верхний предел (b)",
                value=2.0
            )

        st.caption(
            "Если поле точного значения оставить пустым, "
            "платформа попробует найти его автоматически с помощью SymPy. "
            "Если автоматический поиск не удастся, можно ввести значение вручную."
        )

        st.subheader("2. Настройки вычисления")

        col3, col4 = st.columns(2)

        with col3:
            n = st.number_input(
                "Количество разбиений / точек",
                min_value=1,
                max_value=1000000,
                value=100,
                step=1
            )

        with col4:
            seed = st.number_input(
                "Seed для метода Монте-Карло",
                min_value=0,
                value=42,
                step=1
            )

        st.subheader("3. Выбор численных методов")

        method_options = {
            "Левые прямоугольники": left_rectangle,
            "Правые прямоугольники": right_rectangle,
            "Средние прямоугольники": midpoint,
            "Метод трапеций": trapezoidal,
            "Метод Симпсона": simpson,
            "Метод Монте-Карло": monte_carlo
        }

        selected_methods = st.multiselect(
            "Выберите методы для вычисления",
            options=list(method_options.keys()),
            default=list(method_options.keys())
        )

        calculate = st.button(
            "Вычислить интеграл",
            type="primary",
            use_container_width=True
        )

    if calculate:

        if not selected_methods:
            st.warning("Выберите хотя бы один метод.")

        elif a == b:
            st.warning("Пределы интегрирования не должны совпадать.")

        else:
            try:
                f = create_function(expression)

                # Сначала пробуем найти точное значение автоматически.
                exact_value = find_exact_integral(expression, a, b)
                exact_source = "автоматически с помощью SymPy"

                # Если пользователь ввёл эталон вручную,
                # используем его вместо автоматического результата.
                if exact_value_input.strip():
                    exact_value = float(exact_value_input)

                    if not math.isfinite(exact_value):
                        raise ValueError(
                            "Точное значение должно быть конечным числом."
                        )

                    exact_source = "введено пользователем"

                if exact_value is not None:
                    st.success(
                        f"Эталонное значение интеграла: "
                        f"{exact_value:.12g} "
                        f"(найдено {exact_source})."
                    )
                else:
                    st.warning(
                        "Не удалось автоматически найти точное значение. "
                        "Можно ввести его вручную. "
                        "Без эталона абсолютная и относительная погрешности "
                        "рассчитаны не будут."
                    )

                results = []

                st.markdown("---")
                st.subheader("📊 Результаты вычислений")

                progress = st.progress(0)

                for index, method_name in enumerate(selected_methods):
                    method = method_options[method_name]

                    try:
                        start_time = time.perf_counter()

                        if method_name == "Метод Монте-Карло":
                            result = method(
                                f, a, b, int(n), seed=int(seed)
                            )
                        else:
                            result = method(
                                f, a, b, int(n)
                            )

                        execution_time = (
                                time.perf_counter() - start_time
                        )

                        if not math.isfinite(result):
                            raise ValueError(
                                "Метод вернул некорректный результат."
                            )

                        absolute_error = None
                        relative_error = None

                        if exact_value is not None:
                            absolute_error = abs(
                                result - exact_value
                            )

                            if exact_value != 0:
                                relative_error = (
                                        absolute_error /
                                        abs(exact_value) * 100
                                )

                        results.append({
                            "Метод": method_name,
                            "Результат": result,
                            "Абсолютная погрешность": absolute_error,
                            "Относительная погрешность (%)": relative_error,
                            "Время (сек)": execution_time
                        })

                    except Exception as error:
                        st.error(f"{method_name}: {error}")

                    progress.progress(
                        (index + 1) / len(selected_methods)
                    )

                if results:
                    st.success("Вычисления завершены!")

                    df = pd.DataFrame(results)

                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("### 📈 Визуализация функции")

                    try:
                        points = 300

                        x_values = [
                            a + (b - a) * i / (points - 1)
                            for i in range(points)
                        ]

                        y_values = [
                            f(x) for x in x_values
                        ]

                        chart_data = pd.DataFrame({
                            "x": x_values,
                            "f(x)": y_values
                        })

                        st.line_chart(
                            chart_data.set_index("x")
                        )

                    except Exception as error:
                        st.warning(
                            f"Не удалось построить график: {error}"
                        )

                    st.markdown("### 🏆 Лучший результат")

                    if exact_value is not None:
                        best_result = min(
                            results,
                            key=lambda item: item[
                                "Абсолютная погрешность"
                            ]
                        )

                        st.success(
                            f"Наименьшая абсолютная погрешность: "
                            f"{best_result['Метод']}"
                        )

                        st.write(
                            f"Погрешность: "
                            f"{best_result['Абсолютная погрешность']:.12g}"
                        )

                    else:
                        st.info(
                            "Для определения наиболее точного метода "
                            "нужно эталонное значение интеграла."
                        )

                    st.caption(
                        "Время выполнения измеряется отдельно для каждого метода. "
                        "Результат метода Монте-Карло зависит от случайной выборки; "
                        "параметр Seed обеспечивает воспроизводимость вычисления."
                    )

            except Exception as error:
                st.error(f"Ошибка: {error}")


# СРАВНЕНИЕ МЕТОДОВ
elif page == "Сравнение методов / Method Comparison":

    st.title("📊 Сравнение методов")

    st.write(
        "Исследование эффективности шести методов "
        "численного интегрирования."
    )

    st.divider()

    st.subheader("1. Параметры исследования")

    expression = st.text_input(
        "Функция:",
        value="x**2",
        key="compare_expression"
    )

    col1, col2 = st.columns(2)

    with col1:
        a = st.number_input(
            "Нижний предел:",
            value=0.0,
            key="compare_a"
        )

    with col2:
        b = st.number_input(
            "Верхний предел:",
            value=2.0,
            key="compare_b"
        )

    n = st.number_input(
        "Количество разбиений:",
        min_value=2,
        value=100,
        step=2,
        key="compare_n"
    )

    seed = st.number_input(
        "Seed Монте-Карло:",
        value=42,
        step=1,
        key="compare_seed"
    )

    if st.button("Провести сравнение", type="primary"):

        if a >= b:
            st.error("Верхний предел должен быть больше нижнего.")

        else:
            try:
                f = create_function(expression)

                exact_value = find_exact_integral(
                    expression, a, b
                )

                methods = {
                    "Левые прямоугольники": left_rectangle,
                    "Правые прямоугольники": right_rectangle,
                    "Средние прямоугольники": midpoint,
                    "Трапеции": trapezoidal,
                    "Симпсон": simpson,
                    "Монте-Карло": monte_carlo
                }

                results = []

                for name, method in methods.items():

                    start = time.perf_counter()

                    try:
                        if name == "Монте-Карло":
                            result = method(
                                f, a, b, int(n),
                                seed=int(seed)
                            )
                        else:
                            result = method(
                                f, a, b, int(n)
                            )

                        elapsed = time.perf_counter() - start

                        if exact_value is not None:
                            abs_error = abs(
                                exact_value - result
                            )

                            rel_error = (
                                abs_error / abs(exact_value) * 100
                                if exact_value != 0 else None
                            )
                        else:
                            abs_error = None
                            rel_error = None

                        results.append({
                            "Метод": name,
                            "Результат": result,
                            "Абсолютная погрешность": abs_error,
                            "Относительная погрешность (%)": rel_error,
                            "Время (сек)": elapsed
                        })

                    except Exception as error:
                        results.append({
                            "Метод": name,
                            "Результат": None,
                            "Абсолютная погрешность": None,
                            "Относительная погрешность (%)": None,
                            "Время (сек)": None
                        })

                        st.warning(f"{name}: {error}")

                df = pd.DataFrame(results)

                st.divider()

                st.subheader("2. Сравнительная таблица")

                if exact_value is not None:
                    st.success(
                        f"Эталонное значение: {exact_value:.12f}"
                    )
                else:
                    st.warning(
                        "Эталонное значение не найдено. "
                        "Погрешности недоступны."
                    )

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.subheader("3. Сравнение точности")

                if exact_value is not None:

                    error_df = df.dropna(
                        subset=["Абсолютная погрешность"]
                    ).set_index("Метод")

                    if not error_df.empty:
                        st.bar_chart(
                            error_df["Абсолютная погрешность"],
                            y_label="Абсолютная погрешность"
                        )

                st.divider()

                st.subheader("4. Сравнение времени выполнения")

                time_df = df.dropna(
                    subset=["Время (сек)"]
                ).set_index("Метод")

                if not time_df.empty:
                    st.bar_chart(
                        time_df["Время (сек)"],
                        y_label="Время (сек)"
                    )

                st.divider()

                st.subheader("5. Автоматические выводы")

                valid = df.dropna(
                    subset=["Результат", "Время (сек)"]
                )

                if not valid.empty:
                    fastest = valid.loc[
                        valid["Время (сек)"].idxmin()
                    ]

                    st.info(
                        f"Самый быстрый метод: {fastest['Метод']}."
                    )

                if exact_value is not None:

                    valid_errors = df.dropna(
                        subset=["Абсолютная погрешность"]
                    )

                    if not valid_errors.empty:
                        best = valid_errors.loc[
                            valid_errors[
                                "Абсолютная погрешность"
                            ].idxmin()
                        ]

                        worst = valid_errors.loc[
                            valid_errors[
                                "Абсолютная погрешность"
                            ].idxmax()
                        ]

                        st.success(
                            f"Самый точный метод: {best['Метод']}."
                        )

                        st.write(
                            f"Его абсолютная погрешность: "
                            f"{best['Абсолютная погрешность']:.12g}"
                        )

                        st.warning(
                            f"Наибольшая абсолютная погрешность: "
                            f"{worst['Метод']}."
                        )

            except Exception as error:
                st.error(f"Ошибка: {error}")

# АНАЛИЗ ПОГРЕШНОСТЕЙ
elif page == "Анализ погрешностей / Error Analysis":

    st.title("📈 Анализ погрешностей")

    st.write(
        "В этом разделе исследуется, как изменяется точность численных "
        "методов при увеличении количества разбиений."
    )

    st.subheader("Параметры эксперимента")

    expression = st.text_input(
        "Введите функцию f(x):",
        value="x**2",
        key="error_expression"
    )

    col1, col2 = st.columns(2)

    with col1:
        a = st.number_input(
            "Нижний предел интегрирования:",
            value=0.0,
            key="error_a"
        )

    with col2:
        b = st.number_input(
            "Верхний предел интегрирования:",
            value=2.0,
            key="error_b"
        )

    seed = st.number_input(
        "Seed для метода Монте-Карло:",
        min_value=0,
        value=42,
        step=1,
        key="error_seed"
    )

    monte_carlo_repetitions = 30
    n_values = [10, 20, 50, 100, 500, 1000]

    st.caption(
        "В эксперименте используются значения n: "
        + ", ".join(str(value) for value in n_values)
    )
    st.caption(
        f"Для каждого значения n метод Монте-Карло выполняет "
        f"{monte_carlo_repetitions} повторных вычислений."
    )

    if st.button("Провести анализ", key="run_error_analysis"):

        try:
            if a == b:
                st.error("Пределы интегрирования не должны совпадать.")
            else:
                f = create_function(expression)
                exact_value = find_exact_integral(expression, a, b)

                if exact_value is None:
                    st.warning(
                        "Не удалось автоматически найти точное значение "
                        "интеграла. Для построения таблицы и графика "
                        "погрешностей нужен эталонный результат."
                    )
                else:
                    st.success(
                        f"Точное значение интеграла: {exact_value:.12g}"
                    )

                    methods = {
                        "Левые прямоугольники": left_rectangle,
                        "Правые прямоугольники": right_rectangle,
                        "Средние прямоугольники": midpoint,
                        "Трапеции": trapezoidal,
                        "Симпсон": simpson,
                        "Монте-Карло": monte_carlo
                    }

                    results = []
                    monte_carlo_stats = []

                    progress = st.progress(0)
                    total_steps = len(n_values) * len(methods)
                    current_step = 0

                    for n in n_values:
                        for method_name, method_function in methods.items():

                            if method_name == "Монте-Карло":
                                start_time = time.perf_counter()
                                repeated_results = []

                                for repetition in range(
                                        monte_carlo_repetitions
                                ):
                                    result_mc = method_function(
                                        f,
                                        a,
                                        b,
                                        n,
                                        seed=int(seed) + repetition
                                    )
                                    repeated_results.append(result_mc)

                                execution_time = (
                                        time.perf_counter() - start_time
                                )

                                result = (
                                        sum(repeated_results)
                                        / monte_carlo_repetitions
                                )

                                errors = [
                                    abs(value - exact_value)
                                    for value in repeated_results
                                ]

                                monte_carlo_stats.append({
                                    "Количество точек": n,
                                    "Среднее значение": result,
                                    "Средняя погрешность": (
                                            sum(errors) / len(errors)
                                    ),
                                    "Минимальная погрешность": min(errors),
                                    "Максимальная погрешность": max(errors),
                                    "Стандартное отклонение": pd.Series(
                                        repeated_results
                                    ).std()
                                })

                            else:
                                start_time = time.perf_counter()

                                result = method_function(f, a, b, n)

                                execution_time = (
                                        time.perf_counter() - start_time
                                )

                                errors = [abs(result - exact_value)]

                            absolute_error = sum(errors) / len(errors)

                            results.append({
                                "Количество разбиений": n,
                                "Метод": method_name,
                                "Результат": result,
                                "Абсолютная погрешность": absolute_error,
                                "Время (сек)": execution_time
                            })

                            current_step += 1
                            progress.progress(current_step / total_steps)

                    df = pd.DataFrame(results)

                    st.subheader("1. Сравнение погрешностей")

                    error_table = df.pivot(
                        index="Метод",
                        columns="Количество разбиений",
                        values="Абсолютная погрешность"
                    )

                    method_order = [
                        "Левые прямоугольники",
                        "Правые прямоугольники",
                        "Средние прямоугольники",
                        "Трапеции",
                        "Симпсон",
                        "Монте-Карло"
                    ]

                    error_table = error_table.reindex(method_order)
                    error_table.columns = [
                        f"n = {value}" for value in error_table.columns
                    ]

                    st.dataframe(
                        error_table.style.format("{:.8g}"),
                        use_container_width=True
                    )

                    st.subheader(
                        "2. Статистическое исследование метода Монте-Карло"
                    )

                    st.write(
                        f"Для каждого значения n выполнено "
                        f"{monte_carlo_repetitions} независимых вычислений."
                    )

                    mc_df = pd.DataFrame(monte_carlo_stats)

                    st.dataframe(
                        mc_df.style.format({
                            "Среднее значение": "{:.8f}",
                            "Средняя погрешность": "{:.8g}",
                            "Минимальная погрешность": "{:.8g}",
                            "Максимальная погрешность": "{:.8g}",
                            "Стандартное отклонение": "{:.8g}"
                        }),
                        use_container_width=True
                    )

                    st.subheader(
                        "3. Исследование точности метода Монте-Карло"
                    )

                    mc_error_chart = alt.Chart(mc_df).mark_line(
                        point=True
                    ).encode(
                        x=alt.X(
                            "Количество точек:Q",
                            title="Количество случайных точек"
                        ),
                        y=alt.Y(
                            "Средняя погрешность:Q",
                            title="Средняя абсолютная погрешность",
                            scale=alt.Scale(zero=False)
                        ),
                        tooltip=[
                            alt.Tooltip(
                                "Количество точек:Q",
                                title="Количество точек",
                                format="d"
                            ),
                            alt.Tooltip(
                                "Средняя погрешность:Q",
                                title="Средняя погрешность",
                                format=".8g"
                            ),
                            alt.Tooltip(
                                "Стандартное отклонение:Q",
                                title="Стандартное отклонение",
                                format=".8g"
                            )
                        ]
                    ).properties(
                        height=350
                    ).interactive()

                    st.altair_chart(
                        mc_error_chart,
                        use_container_width=True
                    )

                    st.subheader(
                        "4. Зависимость погрешности от числа разбиений"
                    )

                    chart = alt.Chart(df).mark_line(
                        point=True
                    ).encode(
                        x=alt.X(
                            "Количество разбиений:Q",
                            title="Количество разбиений"
                        ),
                        y=alt.Y(
                            "Абсолютная погрешность:Q",
                            title="Абсолютная погрешность"
                        ),
                        color=alt.Color(
                            "Метод:N",
                            title="Метод"
                        ),
                        tooltip=[
                            alt.Tooltip(
                                "Количество разбиений:Q",
                                title="Количество разбиений",
                                format="d"
                            ),
                            alt.Tooltip(
                                "Абсолютная погрешность:Q",
                                title="Погрешность",
                                format=".8g"
                            ),
                            alt.Tooltip(
                                "Метод:N",
                                title="Метод"
                            )
                        ]
                    ).properties(
                        height=450
                    ).interactive()

                    st.altair_chart(
                        chart,
                        use_container_width=True
                    )

                    st.subheader("5. Автоматический анализ")

                    average_errors = (
                        df.groupby("Метод")["Абсолютная погрешность"]
                        .mean()
                        .sort_values()
                    )

                    st.write(
                        "**Наименьшая средняя погрешность:** "
                        f"{average_errors.index[0]}."
                    )

                    st.write(
                        "**Наибольшая средняя погрешность:** "
                        f"{average_errors.index[-1]}."
                    )

                    first_n = min(n_values)
                    last_n = max(n_values)

                    first_results = (
                        df[df["Количество разбиений"] == first_n]
                        [["Метод", "Абсолютная погрешность"]]
                    )

                    last_results = (
                        df[df["Количество разбиений"] == last_n]
                        [["Метод", "Абсолютная погрешность"]]
                    )

                    comparison = first_results.merge(
                        last_results,
                        on="Метод",
                        suffixes=("_при_маленьком_n", "_при_большом_n")
                    )

                    st.write(
                        f"**Изменение погрешности от n = {first_n} "
                        f"до n = {last_n}:**"
                    )

                    for _, row in comparison.iterrows():
                        old_error = row[
                            "Абсолютная погрешность_при_маленьком_n"
                        ]

                        new_error = row[
                            "Абсолютная погрешность_при_большом_n"
                        ]

                        if new_error < old_error:
                            message = "уменьшилась"
                        elif new_error > old_error:
                            message = "увеличилась"
                        else:
                            message = "не изменилась"

                        st.write(
                            f"- **{row['Метод']}**: погрешность {message}."
                        )

                    st.info(
                        "Увеличение числа разбиений обычно повышает точность "
                        "детерминированных методов, но результат зависит от "
                        "свойств функции. У метода Монте-Карло погрешность "
                        "может изменяться немонотонно. В таблице Монте-Карло "
                        "представлены статистики по повторным вычислениям."
                    )


        except Exception as error:
            st.error(
                "Не удалось выполнить анализ. Проверьте функцию, пределы "
                f"интегрирования и параметры. Подробности: {error}"
            )


# ТЕОРЕТИЧЕСКИЕ СВЕДЕНИЯ
elif page == "Теория / Theory":

    st.title("📚 Теоретические сведения")

    st.markdown("""
    ## 1. Что такое численное интегрирование?

    **Численное интегрирование** — это метод приближённого
    вычисления определённых интегралов с помощью математических
    алгоритмов.

    Оно применяется в случаях, когда:
    - невозможно найти первообразную функции в элементарном виде;
    - аналитическое вычисление интеграла является слишком сложным;
    - необходимо получить численное значение интеграла
      с заданной точностью.

    Численное интегрирование широко используется в физике,
    инженерии, экономике, компьютерном моделировании и научных
    исследованиях.

    ## 2. Определённый интеграл

    Определённый интеграл функции на отрезке [a, b]
    записывается следующим образом:
    """)

    st.latex(r"I = \int_a^b f(x)\,dx")

    st.markdown("""
    Геометрически определённый интеграл представляет собой
    ориентированную площадь между графиком функции и осью Ox
    на заданном промежутке.

    Для численного вычисления отрезок [a, b] делится на n
    равных частей.
    """)

    st.latex(r"h = \frac{b-a}{n}")

    st.markdown("""
    Здесь:
    - a — нижний предел интегрирования;
    - b — верхний предел интегрирования;
    - n — количество разбиений;
    - h — длина одного отрезка.

    ## 3. Методы численного интегрирования
    """)

    with st.expander("3.1. Метод левых прямоугольников", expanded=True):
        st.markdown("""
        Метод левых прямоугольников заключается в том,
        что на каждом небольшом отрезке значение функции
        принимается равным её значению в левой точке.

        Площадь каждого прямоугольника вычисляется как
        произведение его ширины на высоту.
        """)
        st.latex(r"I \approx h\sum_{i=0}^{n-1}f(a+ih)")
        st.markdown("""
        **Особенности метода:**
        - простой алгоритм реализации;
        - невысокая вычислительная сложность;
        - точность зависит от количества разбиений;
        - для возрастающих функций обычно даёт заниженный результат.
        """)

    with st.expander("3.2. Метод правых прямоугольников"):
        st.markdown("""
        В этом методе высота каждого прямоугольника определяется
        значением функции в правой точке соответствующего отрезка.
        """)
        st.latex(r"I \approx h\sum_{i=1}^{n}f(a+ih)")
        st.markdown("""
        **Особенности метода:**
        - прост в реализации;
        - использует правые концы отрезков;
        - для возрастающих функций обычно даёт завышенный результат;
        - точность повышается при увеличении количества разбиений.
        """)

    with st.expander("3.3. Метод средних прямоугольников"):
        st.markdown("""
        Метод средних прямоугольников использует значение функции
        в середине каждого отрезка разбиения.

        Такой подход часто обеспечивает более высокую точность,
        чем методы левых и правых прямоугольников.
        """)
        st.latex(
            r"I \approx h\sum_{i=0}^{n-1}"
            r"f\left(a+\left(i+\frac{1}{2}\right)h\right)"
        )
        st.markdown("""
        **Особенности метода:**
        - использует середины отрезков;
        - обычно точнее методов левых и правых прямоугольников;
        - имеет второй порядок точности для достаточно гладких функций;
        - подходит для широкого круга практических задач.
        """)

    with st.expander("3.4. Метод трапеций"):
        st.markdown("""
        Метод трапеций заменяет участок графика функции
        прямолинейным отрезком между соседними точками.

        Площадь под графиком приближённо вычисляется
        суммой площадей трапеций.
        """)
        st.latex(
            r"I \approx h\left("
            r"\frac{f(a)+f(b)}{2}"
            r"+\sum_{i=1}^{n-1}f(a+ih)\right)"
        )
        st.markdown("""
        **Особенности метода:**
        - учитывает значения функции на границах отрезков;
        - подходит для непрерывных функций;
        - обычно точнее методов левых и правых прямоугольников;
        - имеет второй порядок точности для достаточно гладких функций.
        """)

    with st.expander("3.5. Метод Симпсона"):
        st.markdown("""
        Метод Симпсона основан на приближении функции
        параболами второго порядка.

        Вместо прямых линий, как в методе трапеций,
        используются квадратичные полиномы.
        """)
        st.latex(
            r"I \approx \frac{h}{3}\left("
            r"f(a)+f(b)"
            r"+4\sum_{\substack{i=1\\i\text{ нечётное}}}^{n-1}f(a+ih)"
            r"+2\sum_{\substack{i=2\\i\text{ чётное}}}^{n-2}f(a+ih)"
            r"\right)"
        )
        st.markdown("""
        **Особенности метода:**
        - обычно обеспечивает высокую точность для гладких функций;
        - использует параболическую аппроксимацию;
        - количество разбиений должно быть чётным;
        - имеет четвёртый порядок точности для достаточно гладких функций.
        """)

    with st.expander("3.6. Метод Монте-Карло"):
        st.markdown("""
        Метод Монте-Карло основан на использовании случайных точек.

        На отрезке [a, b] случайным образом выбираются n точек.
        Затем вычисляются значения функции в этих точках,
        а результат определяется через среднее арифметическое.
        """)
        st.latex(
            r"I \approx \frac{b-a}{n}"
            r"\sum_{i=1}^{n}f(x_i)"
        )
        st.markdown("""
        **Особенности метода:**
        - использует случайные числа;
        - может применяться для сложных многомерных задач;
        - результат зависит от случайной выборки;
        - увеличение количества точек обычно повышает точность
          в статистическом смысле;
        - для воспроизводимости результатов можно использовать
          фиксированное начальное значение генератора случайных чисел.
        """)

    st.markdown("---")
    st.header("4. Погрешность численного интегрирования")

    st.markdown("""
    Поскольку численные методы дают приближённый результат,
    возникает разница между приближённым и точным значением интеграла.
    Эта разница называется погрешностью.
    """)

    st.subheader("Абсолютная погрешность")
    st.latex(
        r"\Delta = |I_{\text{точное}}-I_{\text{приближённое}}|"
    )
    st.markdown("""
    Абсолютная погрешность показывает, насколько численный
    результат отличается от точного значения.
    """)

    st.subheader("Относительная погрешность")
    st.latex(
        r"\delta = \frac{\Delta}{|I_{\text{точное}}|}\cdot 100\%"
    )
    st.markdown("""
    Относительная погрешность выражается в процентах
    и позволяет оценить точность результата относительно
    величины самого интеграла.

    Если точное значение интеграла равно нулю,
    относительная погрешность в таком виде не определяется.
    """)

    st.markdown("---")
    st.header("5. Сравнение методов")

    comparison_data = {
        "Метод": [
            "Левые прямоугольники",
            "Правые прямоугольники",
            "Средние прямоугольники",
            "Трапеции",
            "Симпсона",
            "Монте-Карло"
        ],
        "Основной принцип": [
            "Левая точка",
            "Правая точка",
            "Средняя точка",
            "Линейная аппроксимация",
            "Параболическая аппроксимация",
            "Случайная выборка"
        ],
        "Особенность": [
            "Простой алгоритм",
            "Простой алгоритм",
            "Часто более высокая точность",
            "Учитывает границы отрезков",
            "Высокая точность для гладких функций",
            "Вероятностный характер результата"
        ]
    }

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    ## 6. Вывод

    Каждый метод численного интегрирования имеет свои преимущества
    и ограничения.

    Нельзя утверждать, что один метод всегда является самым точным
    или самым быстрым. Результат зависит от вида функции,
    интервала интегрирования и количества разбиений.

    Поэтому для выбора подходящего метода необходимо сравнивать
    полученные результаты, погрешности и время выполнения.

    Именно такую задачу решает разработанная платформа:
    она позволяет исследовать работу различных методов
    численного интегрирования и выбирать наиболее подходящий
    для конкретной математической задачи.
    """)
