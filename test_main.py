# -*- coding: utf-8 -*-
import pytest
from fastapi.testclient import TestClient
from main import app


# === Фикстура: изолированный тестовый клиент ===
@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


# === Тест 1: Позитивный кейс (валидный инференс) ===
def test_predict_success(client):
    valid_payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    response = client.post("/v1/predict", json=valid_payload)

    # Проверяем статус-код
    assert response.status_code == 200

    # Парсим тело ответа
    response_json = response.json()

    # Проверяем наличие всех обязательных полей контракта IrisResponseData
    assert "predicted_class" in response_json
    assert "probabilities" in response_json
    assert "model_status" in response_json

    # Верифицируем типы данных
    assert isinstance(response_json["predicted_class"], int)
    assert isinstance(response_json["probabilities"], list)
    assert len(response_json["probabilities"]) >= 2  # Модель возвращает вероятности по всем классам
    assert response_json["model_status"] == "iris_onnx_v1.0"


# === Тест 2: Негативный кейс — отрицательное значение (блокировка Pydantic) ===
def test_predict_negative_value_error(client):
    invalid_payload = {
        "sepal_length": -5.1,  # Ошибка валидации Pydantic (gt=0)
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    response = client.post("/v1/predict", json=invalid_payload)

    # Утверждаем, что сервер ОБЯЗАН вернуть ошибку валидации 422
    assert response.status_code == 422

    # Проверяем, что в сообщении об ошибке Pydantic явно указал причину
    assert "Input should be greater than 0" in response.text


# === Тест 3: Негативный кейс — неверный тип данных (строка вместо числа) ===
def test_predict_type_error(client):
    invalid_payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": "string_data"  # Вместо числа 0.2 передаем строку
    }
    response = client.post("/v1/predict", json=invalid_payload)

    # Утверждаем, что сервер заблокировал некорректный тип данных
    assert response.status_code == 422
    assert "unable to parse string as a number" in response.text


# === Тест 4: Негативный кейс — пустой JSON-пакет ===
def test_predict_empty_payload_error(client):
    # Отправляем пустой словарь
    response = client.post("/v1/predict", json={})

    assert response.status_code == 422
    assert "Field required" in response.text