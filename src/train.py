# Імпорт бібліотек
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # модель
from sklearn.metrics import classification_report     # метрики
import joblib                                         # збереження моделі

from preprocessing import preprocess_data             # наша функція

# Завантаження даних
df = pd.read_csv('data/raw/internet_service_churn.csv')

# Обробка даних
X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)


# Створення моделі
model = RandomForestClassifier(random_state=42)

# навчання моделі
model.fit(X_train, y_train)

# Крос-валідація
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')

print("\n=== CROSS-VALIDATION (F1) ===")
print("Scores:", scores)
print("Mean F1:", scores.mean())

# Оцінка моделі
y_pred = model.predict(X_test)

print("Результати моделі:")
print(classification_report(y_test, y_pred))

# Матриця помилок (Confusion Matrix)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)  # обчислюємо матрицю

disp = ConfusionMatrixDisplay(confusion_matrix=cm)  # створюємо об'єкт
disp.plot()  # будуємо графік
plt.title("Confusion Matrix")    # додаємо заголовок
plt.savefig("models/confusion_matrix.png")    # зберігаємо зображення у файл
plt.show(block=False)        # показуємо графік (без блокування виконання)
plt.pause(7)            # тримаємо графік відкритим 7 секунд
plt.close()       # закриваємо вікно графіка

print("\n=== FEATURE IMPORTANCE ===")      # заголовок в консолі

import pandas as pd       # імпортуємо pandas (для створення таблиці)

importances = model.feature_importances_     # отримуємо важливість кожної ознаки з моделі

# створюємо DataFrame з назвами ознак та їх важливістю
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values(by='importance', ascending=False)   # сортуємо за спаданням важливості

# виводимо топ-10 найважливіших ознак
for i, row in importance_df.head(10).iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

# Збереження моделі
joblib.dump(model, 'models/model.pkl')   # модель
joblib.dump(scaler, 'models/scaler.pkl') # scaler