# === ЭТАП 1: Сборщик (Builder) ===
FROM python:3.10-slim AS builder
WORKDIR /build

# Устанавливаем системные компиляторы (gcc, g++), нужные для сборки некоторых зависимостей
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Компилируем пакеты в готовые бинарные wheels (весь «мусор» сборки останется в этом слое)
RUN pip wheel --no-cache-dir --wheel-dir=/build/wheels -r requirements.txt

# === ЭТАП 2: Финальный продакшен-образ ===
FROM python:3.10-slim AS production
WORKDIR /app

# Извлекаем готовые скомпилированные библиотеки и манифест из первого этапа
COPY --from=builder /build/wheels /wheels
COPY --from=builder /build/requirements.txt .

# Установка строго из локальных wheels без обращения к интернету, затем очистка папки
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Копируем бинарный граф весов и код инференса
COPY iris_model.onnx .
COPY main.py .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]