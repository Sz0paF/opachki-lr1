import json
import pandas as pd
from scipy import stats


def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    # Эталонная выборка (из ЛР1)
    reference_data = pd.DataFrame([
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
        [4.6, 3.1, 1.5, 0.2],
        [5.0, 3.6, 1.4, 0.2]
    ], columns=feature_names)

    # Текущие данные (аномальный трафик от Locust)
    current_data = pd.DataFrame([
        [12.1, 8.5, 15.0, 4.5],
        [12.8, 8.2, 15.2, 4.9],
        [11.9, 8.7, 14.8, 4.2],
        [13.1, 8.9, 15.5, 4.8],
        [12.5, 8.4, 15.1, 4.7]
    ], columns=feature_names)

    # Применяем двухвыборочный тест Колмогорова-Смирнова к каждому признаку
    drifted_features = []
    drift_results = {}

    for feature in feature_names:
        stat, p_value = stats.ks_2samp(reference_data[feature], current_data[feature])
        is_drifted = p_value < 0.05
        drift_results[feature] = {
            "statistic": float(stat),
            "p_value": float(p_value),
            "drifted": bool(is_drifted)
        }
        if is_drifted:
            drifted_features.append(feature)

    number_of_features = len(feature_names)
    number_of_drifted_features = len(drifted_features)
    share_of_drifted_features = number_of_drifted_features / number_of_features

    print(f"Всего проанализировано признаков: {number_of_features}")
    print(f"Количество признаков с зафиксированным дрейфом: {number_of_drifted_features}")
    print(f"Доля сдрейфовавших признаков: {share_of_drifted_features:.2%}")
    print()

    ALERT_THRESHOLD = 0.50
    print("Проверка контура безопасности ИИ-системы...")

    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(f"ВНИМАНИЕ: Доля дефектных фичей ({share_of_drifted_features:.2%}) превысила порог {ALERT_THRESHOLD:.2%}")
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("Рекомендация: Немедленно запустить конвейер Continuous Training для переобучения.")
        print("=" * 70)
    else:
        print("✅ Контур безопасности в норме. Распределение стабильно, инференс адекватен.")

    # Сохраняем JSON-отчёт
    with open("drift_results.json", "w", encoding="utf-8") as f:
        json.dump(drift_results, f, indent=2, ensure_ascii=False)
    print(f"\nJSON-отчёт сохранён: drift_results.json")

    return drift_results


if __name__ == "__main__":
    detect_drift()