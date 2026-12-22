# -*- coding: utf-8 -*-
import os
import time
from typing import List
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST


# === МЕТРИКИ PROMETHEUS ===
PREDICTIONS_COUNTER = Counter(
    "predictions_total",
    "Суммарное количество обработанных запросов на инференс",
    labelnames=["predicted_class", "model_version"]
)

INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds",
    "Время выполнения полного цикла инференса модели в секундах",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")]
)


# === Глобальная переменная для сессии ONNX (Singleton) ===
onnx_session = None


# === Управление жизненным циклом (lifespan) ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    model_path = "iris_model.onnx"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    print(">>> Инициализация сервера: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession(
        model_path, providers=["CPUExecutionProvider"]
    )
    print(">>> ONNX model loaded into memory (Singleton lifespan initialized).")

    yield

    print(">>> Остановка сервера: освобождение ресурсов памяти...")
    del onnx_session
    onnx_session = None


# === Инициализация FastAPI ===
app = FastAPI(
    title="Iris ONNX Inference API with Prometheus",
    version="1.0.0",
    lifespan=lifespan,
)


# === Pydantic-схемы ===
class IrisRequestData(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Длина чашелистика в см", examples=[5.1])
    sepal_width: float = Field(..., gt=0, description="Ширина чашелистика в см", examples=[3.5])
    petal_length: float = Field(..., gt=0, description="Длина лепестка в см", examples=[1.4])
    petal_width: float = Field(..., gt=0, description="Ширина лепестка в см", examples=[0.2])


class IrisResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0, 1 или 2)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей по классам")
    model_status: str = Field(..., description="Системный статус и версия инференса")


# === Синхронный эндпоинт ===
@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    start_time = time.time()

    if onnx_session is None:
        PREDICTIONS_COUNTER.labels(predicted_class="error", model_version="iris_onnx_v1.0").inc()
        raise HTTPException(status_code=500, detail="Model session is not initialized")

    input_array = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]], dtype=np.float32)

    input_name = onnx_session.get_inputs()[0].name

    try:
        raw_predictions = onnx_session.run(None, {input_name: input_array})
        predicted_class = int(raw_predictions[0][0])
        prob_dict = raw_predictions[1][0]

        if isinstance(prob_dict, dict):
            probabilities = [float(prob_dict[k]) for k in sorted(prob_dict.keys())]
        else:
            probabilities = [float(x) for x in prob_dict]

        # === МЕТРИКИ ===
        PREDICTIONS_COUNTER.labels(
            predicted_class=str(predicted_class),
            model_version="iris_onnx_v1.0"
        ).inc()

        duration = time.time() - start_time
        INFERENCE_LATENCY.observe(duration)

    except Exception as e:
        PREDICTIONS_COUNTER.labels(predicted_class="error", model_version="iris_onnx_v1.0").inc()
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": "iris_onnx_v1.0",
    }


# === Технический эндпоинт /metrics ===
@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)