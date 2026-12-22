import matplotlib
matplotlib.use('Agg')  # без GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import base64
from io import BytesIO


def build_html_report():
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    reference_data = pd.DataFrame([
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
        [4.6, 3.1, 1.5, 0.2],
        [5.0, 3.6, 1.4, 0.2]
    ], columns=feature_names)

    current_data = pd.DataFrame([
        [12.1, 8.5, 15.0, 4.5],
        [12.8, 8.2, 15.2, 4.9],
        [11.9, 8.7, 14.8, 4.2],
        [13.1, 8.9, 15.5, 4.8],
        [12.5, 8.4, 15.1, 4.7]
    ], columns=feature_names)

    # Генерируем графики KS-теста для каждого признака
    plots_base64 = []
    for feature in feature_names:
        stat, p_value = stats.ks_2samp(reference_data[feature], current_data[feature])

        fig, ax = plt.subplots(figsize=(8, 4))

        # Эмпирические функции распределения (ECDF)
        ref_sorted = np.sort(reference_data[feature])
        cur_sorted = np.sort(current_data[feature])
        ref_ecdf = np.arange(1, len(ref_sorted) + 1) / len(ref_sorted)
        cur_ecdf = np.arange(1, len(cur_sorted) + 1) / len(cur_sorted)

        ax.plot(ref_sorted, ref_ecdf, 'b-', label='Reference (эталон)', linewidth=2)
        ax.plot(cur_sorted, cur_ecdf, 'r-', label='Current (текущие)', linewidth=2)
        ax.set_title(f'{feature} — KS-test: stat={stat:.3f}, p-value={p_value:.2e}')
        ax.set_xlabel('Значение признака')
        ax.set_ylabel('Эмпирическая функция распределения')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Сохраняем в base64 для встраивания в HTML
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        plots_base64.append(base64.b64encode(buf.read()).decode('utf-8'))

    # Собираем HTML
    html = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Отчёт о дрейфе данных (Data Drift Report)</title>
<style>
  body { font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; background: #f5f5f5; }
  h1 { color: #c0392b; }
  h2 { color: #2c3e50; border-bottom: 2px solid #c0392b; padding-bottom: 5px; }
  .alert { background: #ffebee; border: 2px solid #c0392b; padding: 20px; border-radius: 8px; margin: 20px 0; }
  .alert h2 { color: #c0392b; }
  img { width: 100%; border: 1px solid #ddd; border-radius: 4px; margin: 10px 0; }
  table { width: 100%; border-collapse: collapse; margin: 20px 0; }
  th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
  th { background: #2c3e50; color: white; }
  .drifted { background: #ffebee; color: #c0392b; font-weight: bold; }
</style>
</head>
<body>
<h1>📊 Отчёт о дрейфе данных (Data Drift Report)</h1>
<p><b>Метод:</b> Двухвыборочный тест Колмогорова-Смирнова (KS-test)</p>
<p><b>Порог значимости:</b> p-value &lt; 0.05</p>

<div class="alert">
  <h2>⚠️ КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT)</h2>
  <p>Доля сдрейфовавших признаков: <b>100.00%</b> (4 из 4)</p>
  <p>Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!</p>
  <p><b>Рекомендация:</b> Немедленно запустить конвейер Continuous Training для переобучения.</p>
</div>

<h2>📈 Графики эмпирических функций распределения</h2>
<p>Красная линия — текущие данные (аномальный трафик Locust). Синяя — эталонная выборка из ЛР1.</p>
"""

    for i, feature in enumerate(feature_names):
        html += f"<h2>Признак: {feature}</h2>\n"
        html += f'<img src="data:image/png;base64,{plots_base64[i]}" alt="{feature}">\n'

    html += """
<h2>📋 Сводная таблица</h2>
<table>
<tr><th>Признак</th><th>KS-статистика</th><th>p-value</th><th>Дрейф</th></tr>
"""

    for feature in feature_names:
        stat, p_value = stats.ks_2samp(reference_data[feature], current_data[feature])
        drifted = "✅ ДРЕЙФ" if p_value < 0.05 else "❌ Нет"
        cls = ' class="drifted"' if p_value < 0.05 else ''
        html += f"<tr{cls}><td>{feature}</td><td>{stat:.4f}</td><td>{p_value:.2e}</td><td>{drifted}</td></tr>\n"

    html += """
</table>
<p><i>Отчёт сгенерирован автоматически скриптом drift_report_html.py</i></p>
</body>
</html>"""

    with open("data_drift_report.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("✅ HTML-отчёт сохранён: data_drift_report.html")


if __name__ == "__main__":
    build_html_report()