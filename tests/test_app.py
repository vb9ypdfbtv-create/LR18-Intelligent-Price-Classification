import math
import unittest

import pandas as pd

import app


SCENARIOS = [
    ("обычный", "Подсвечник", 3, "United Kingdom", "85123A", None),
    ("обычный", "Подставка для торта", 2, "United Kingdom", "22423", None),
    ("обычный", "Формы для кексов", 6, "France", "21212", None),
    ("обычный", "Будильник", 4, "Germany", "22727", None),
    ("обычный", "Держатель для попкорна", 12, "United Kingdom", "22197", None),
    ("сложный", "Возврат сумки", -3, "Germany", "85099B", None),
    ("сложный", "Нулевое количество", 0, "France", "20725", None),
    ("сложный", "Новый неизвестный код", 1000, "Australia", "UNKNOWN_TEST_CODE", None),
    (
        "некорректный",
        "Текст вместо количества",
        "abc",
        "France",
        "85123A",
        "Ошибка: количество должно быть числом.",
    ),
    (
        "некорректный",
        "Пустой код товара",
        3,
        "France",
        "",
        "Ошибка: введи код товара.",
    ),
]


class InterfaceTests(unittest.TestCase):
    def test_ten_required_scenarios(self):
        self.assertIs(app.demo.fn, app.predict)
        results = []
        for number, (kind, description, quantity, country, code, error) in enumerate(
            SCENARIOS,
            start=1,
        ):
            with self.subTest(scenario=description):
                result = app.predict(quantity, country, code)
                if error is not None:
                    self.assertEqual(result, error)
                    status = "корректно отклонён"
                else:
                    predicted_class = result.splitlines()[0].split(": ", 1)[1]
                    probabilities = result.split(
                        "Вероятности ценовых категорий:\n",
                        1,
                    )[1].split("\n\n", 1)[0]
                    probability_values = [
                        float(line.rsplit(": ", 1)[1].removesuffix("%")) / 100
                        for line in probabilities.splitlines()
                    ]
                    factors = result.split(
                        f"Пять факторов для прогноза «{predicted_class}»:\n",
                        1,
                    )[1].split("\n\n", 1)[0].splitlines()

                    self.assertIn(predicted_class, app.metadata["classes"])
                    self.assertEqual(len(probability_values), 3)
                    self.assertTrue(
                        all(math.isfinite(value) and 0 <= value <= 1
                            for value in probability_values)
                    )
                    self.assertAlmostEqual(sum(probability_values), 1, delta=0.0002)
                    self.assertEqual(len(factors), 5)
                    status = "получен прогноз"

                results.append(
                    {
                        "№": number,
                        "Тип": kind,
                        "Сценарий": description,
                        "Вход Quantity": quantity,
                        "Страна": country,
                        "Код товара": code,
                        "Ожидание": error or "прогноз с вероятностями и пятью SHAP-факторами",
                        "Результат": (
                            result.splitlines()[0]
                            if error
                            else (
                                f"{result.splitlines()[0]}; "
                                f"три вероятности; пять SHAP-факторов"
                            )
                        ),
                        "Статус": status,
                    }
                )
                print(
                    f"  PASS {number:02d} {description} "
                    f"[{code or 'пустой код'}]: {result.splitlines()[0]}"
                )

        counts = pd.Series([scenario[0] for scenario in SCENARIOS]).value_counts()
        self.assertEqual(counts.to_dict(), {"обычный": 5, "сложный": 3, "некорректный": 2})
        pd.DataFrame(results).to_csv(
            app.RESULTS / "test_scenarios.csv",
            index=False,
            encoding="utf-8-sig",
        )

    def test_rejects_nonfinite_quantity(self):
        for quantity in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(quantity=quantity):
                self.assertEqual(
                    app.predict(quantity, "France", "85123A"),
                    "Ошибка: введено некорректное числовое значение.",
                )

    def test_rejects_unknown_country_and_long_code(self):
        self.assertEqual(
            app.predict(3, "Unknown country", "85123A"),
            "Ошибка: выбери страну из списка.",
        )
        self.assertIn(
            "не должен быть длиннее",
            app.predict(3, "France", "X" * 65),
        )


if __name__ == "__main__":
    unittest.main()
