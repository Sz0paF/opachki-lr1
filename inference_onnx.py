import numpy as np
import onnxruntime as ort

def main():
    print("Инициализация движка ONNX Runtime...")
    session = ort.InferenceSession("iris_model.onnx", providers=["CPUExecutionProvider"])

    input_name = session.get_inputs()[0].name
    print(f"Модель ожидает входной тензор с именем: '{input_name}'")

    dummy_input = np.array([[0.5, 0.2, 0.8, 0.1],
                            [0.1, 0.9, 0.4, 0.7]], dtype=np.float32)
    print(f"Входной вектор данных:\n{dummy_input}")

    raw_predictions = session.run(None, {input_name: dummy_input})
    predicted_classes = raw_predictions[0]
    probabilities = raw_predictions[1]

    print("\nРезультаты инференса от ONNX Runtime:")
    print(f"Предсказанные классы: {predicted_classes}")
    print(f"Матрица вероятностей классов:\n{probabilities}")

if __name__ == "__main__":
    main()