# -*- coding: utf-8 -*-
from typing import List
from contextlib import asynccontextmanager
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# === Глобальная переменная для сессии ONNX (Singleton) ===
onnx_session = None


# === Управление жизненным циклом (lifespan) ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    model_path = "iris_model.onnx"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            f"Current dir: {os.getcwd()}"
        )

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
    title="Iris ONNX Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


# === Pydantic-схемы ===
class IrisRequestData(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Длина чашелистика в см", examples=[5.1])
    sepal_width:  float = Field(..., gt=0, description="Ширина чашелистика в см", examples=[3.5])
    petal_length: float = Field(..., gt=0, description="Длина лепестка в см", examples=[1.4])
    petal_width:  float = Field(..., gt=0, description="Ширина лепестка в см", examples=[0.2])


class IrisResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0, 1 или 2)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей по классам")
    model_status: str = Field(..., description="Системный статус и версия инференса")


# === Синхронный эндпоинт (def, не async def!) ===
@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    if onnx_session is None:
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

        # Извлекаем предсказанный класс (numpy array -> int)
        predicted_class = int(raw_predictions[0][0])

        # === ИСПРАВЛЕНИЕ: raw_predictions[1] — это список словарей ===
        # Формат: [{0: 0.52, 1: 0.48}] или [{0: 0.1, 1: 0.3, 2: 0.6}]
        prob_dict = raw_predictions[1][0]

        if isinstance(prob_dict, dict):
            # Сортируем по ключам и берём значения
            probabilities = [float(prob_dict[k]) for k in sorted(prob_dict.keys())]
        else:
            # На случай, если модель вернёт обычный массив
            probabilities = [float(x) for x in prob_dict]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": "iris_onnx_v1.1_updated",
    }