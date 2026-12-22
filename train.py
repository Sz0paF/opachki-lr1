import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn

# 1. Подключение к запущенному серверу MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Название эксперимента (как в методичке)
experiment_name = "iris_classification_experiment"
mlflow.set_experiment(experiment_name)

# ============================================================
# ЗДЕСЬ МЕНЯЕМ ПАРАМЕТРЫ ПЕРЕД КАЖДЫМ ИЗ 3 ЗАПУСКОВ
# ============================================================
RUN_NAME          = "RandomForest_Run_1"   # запуск 2: "RandomForest_Run_2", запуск 3: "RandomForest_Run_3"
N_ESTIMATORS      = 200                     # запуск 2: 10,   запуск 3: 200
MAX_DEPTH         = 15                       # запуск 2: 2,    запуск 3: 15
RANDOM_STATE      = 42
DATASET_VERSION   = "v2.0"
# ============================================================


def main():
    # Открываем контекстный менеджер одного уникального запуска
    with mlflow.start_run(run_name=RUN_NAME):

        # --- Симуляция загрузки данных (датасет версионируется в DVC) ---
        np.random.seed(RANDOM_STATE)
        X = np.random.rand(200, 4)
        y = np.random.choice([0, 1], size=200)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )

        # --- Логирование входных параметров (Backend Store) ---
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth", MAX_DEPTH)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("dataset_version", DATASET_VERSION)  # связь с DVC

        # --- Обучение модели ---
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)

        # --- Симуляция логирования train_loss по эпохам (шагам) ---
        # MLflow построит по этим точкам график сходимости
        epochs = 10
        for epoch in range(epochs):
            simulated_loss = 1.0 / (epoch + 1)   # loss уменьшается
            mlflow.log_metric("train_loss", simulated_loss, step=epoch)

        # --- Оценка и логирование метрик (Backend Store) ---
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='macro')

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # --- Логирование финальной модели как артефакта (Artifact Store) ---
        # Именно эта строка создаёт папку random_forest_model/ в Artifacts!
        # skops_trusted_types — обход ошибки UntrustedTypesFoundException
        mlflow.sklearn.log_model(
            model,
            "random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # --- График важности признаков (feature_importance.png) ---
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(range(X.shape[1]), model.feature_importances_, color="steelblue")
        ax.set_yticks(range(X.shape[1]))
        ax.set_yticklabels([f"feature_{i}" for i in range(X.shape[1])])
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance (Random Forest)")
        fig.tight_layout()
        fig.savefig("feature_importance.png")
        mlflow.log_artifact("feature_importance.png")
        plt.close(fig)

        # --- Матрица ошибок (confusion_matrix.png) ---
        cm = confusion_matrix(y_test, predictions)
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        im = ax2.imshow(cm, interpolation="nearest", cmap="Blues")
        ax2.set_title("Confusion Matrix")
        fig2.colorbar(im, ax=ax2)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax2.text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="black")
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("True")
        fig2.tight_layout()
        fig2.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")
        plt.close(fig2)

        print(f"Готово: {RUN_NAME} | accuracy={acc:.3f} | f1={f1:.3f}")


if __name__ == "__main__":
    main()