import json
import math
import os
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import sklearn
import shap


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
metadata = json.loads((RESULTS / "model_metadata.json").read_text(encoding="utf-8"))
saved_sklearn_version = metadata.get("library_versions", {}).get("scikit-learn")
if saved_sklearn_version != sklearn.__version__:
    raise RuntimeError(
        "Версия scikit-learn не совпадает с версией сохранённой модели: "
        f"требуется {saved_sklearn_version}, установлена {sklearn.__version__}. "
        "Установите зависимости из requirements.txt."
    )
model = joblib.load(RESULTS / "intelligent_system_model.joblib")
shap_background = joblib.load(RESULTS / "shap_background.joblib")
features = metadata["features"]
countries = [
    feature.removeprefix("Country_")
    for feature in features
    if feature.startswith("Country_")
]
MAX_STOCK_CODE_LENGTH = 64

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]
transformed_names = preprocessor.get_feature_names_out()
feature_groups = {feature: [] for feature in features}
for position, transformed_name in enumerate(transformed_names):
    if transformed_name.startswith("numeric__"):
        feature_groups["Quantity"].append(position)
    elif transformed_name.startswith("stock_code__"):
        feature_groups["StockCode"].append(position)
    elif transformed_name.startswith("countries__"):
        feature_name = transformed_name.split("__", 1)[1]
        feature_groups[feature_name].append(position)

shap_explainer = shap.Explainer(
    classifier,
    shap_background,
    feature_names=transformed_names,
)


def explain_prediction(row, predicted_class):
    transformed_row = preprocessor.transform(row)
    explanation = shap_explainer(transformed_row)
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]

    class_position = list(model.classes_).index(predicted_class)
    contributions = {
        feature: values[0, positions, class_position].sum()
        for feature, positions in feature_groups.items()
        if positions
    }
    top_features = sorted(
        contributions.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:5]
    return "\n".join(
        f"• {feature.replace('Country_', 'Страна: ').replace('StockCode', 'Код товара').replace('Quantity', 'Количество')}: "
        f"{'в сторону' if contribution >= 0 else 'против'} выбранной категории "
        f"(SHAP = {contribution:+.4f})"
        for feature, contribution in top_features
    )


def predict(quantity, country, stock_code):
    if quantity is None:
        return "Ошибка: введи количество товара."
    try:
        quantity = float(quantity)
    except (TypeError, ValueError):
        return "Ошибка: количество должно быть числом."
    if not math.isfinite(quantity):
        return "Ошибка: введено некорректное числовое значение."
    if country not in countries:
        return "Ошибка: выбери страну из списка."
    if stock_code is None or not str(stock_code).strip():
        return "Ошибка: введи код товара."
    stock_code = str(stock_code).strip()
    if len(stock_code) > MAX_STOCK_CODE_LENGTH:
        return (
            f"Ошибка: код товара не должен быть длиннее "
            f"{MAX_STOCK_CODE_LENGTH} символов."
        )

    row_data = {feature: 0.0 for feature in features}
    row_data["Quantity"] = quantity
    row_data["StockCode"] = stock_code
    row_data[f"Country_{country}"] = 1.0
    row = pd.DataFrame([row_data])[features]

    predicted_class = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    probability_text = "\n".join(
        f"• {class_name}: {probability:.2%}"
        for class_name, probability in zip(model.classes_, probabilities)
    )
    explanation_text = explain_prediction(row, predicted_class)

    return (
        f"Предсказанная ценовая категория: {predicted_class}\n\n"
        "Вероятности ценовых категорий:\n"
        f"{probability_text}\n\n"
        f"Пять факторов для прогноза «{predicted_class}»:\n"
        f"{explanation_text}\n\n"
        "Знак SHAP показывает направление вклада признака в выбранную категорию, "
        "но не причинную связь. Вероятности модели не обязательно откалиброваны; результат является "
        "предварительной оценкой категории, а не точной ценой."
    )


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(
            label="Количество товара",
            info="Введите число единиц. Для возврата можно указать отрицательное количество.",
            value=3,
        ),
        gr.Dropdown(
            choices=countries,
            value="United Kingdom",
            label="Страна заказа",
            info="Выберите страну из списка.",
        ),
        gr.Textbox(
            label="Код товара",
            value="85123A",
            placeholder="Введите код, например 85123A",
            info="Код можно найти в исходной таблице заказов.",
            max_length=MAX_STOCK_CODE_LENGTH,
        ),
    ],
    outputs=gr.Textbox(label="Результат предсказания", lines=15, max_lines=30),
    title="Интеллектуальная система классификации цен",
    description=(
        "Введите количество, страну и код товара. Система покажет прогноз, "
        "вероятности трёх ценовых категорий и пять факторов SHAP."
    ),
    submit_btn="Получить прогноз",
    clear_btn="Очистить поля",
)


if __name__ == "__main__":
    # В Google Colab создаётся публичная ссылка; локально приложение запускается без неё.
    is_colab = os.path.exists("/content") or "COLAB_RELEASE_TAG" in os.environ
    demo.launch(share=is_colab, theme=gr.themes.Soft(primary_hue="orange", neutral_hue="stone"))
