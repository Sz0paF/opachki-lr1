import pandas as pd
from sklearn import datasets

# Загружаем датасет Iris из scikit-learn
iris = datasets.load_iris()

# Создаём DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Добавляем столбец с названием класса (целевой признак)
df['species'] = iris.target
# (опционально) можно заменить цифры на текстовые названия классов
# df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# Создаём папку data, если её ещё нет
import os
os.makedirs('data', exist_ok=True)

# Сохраняем как data/dataset.csv
df.to_csv('data/dataset.csv', index=False)

print("Файл data/dataset.csv успешно создан!")