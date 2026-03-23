# Імпорт бібліотек
import pandas as pd
from sklearn.model_selection import train_test_split  # для розділення даних
from sklearn.preprocessing import StandardScaler      # для масштабування


# Функція обробки даних
def preprocess_data(df):
    
    # Видалення зайвих колонок
    if 'id' in df.columns:
        df = df.drop('id', axis=1)  # видаляємо ID, бо він не несе корисної інформації

    # Обробка пропущених значень
   
    # заповнюємо числові пропуски медіаною
    df = df.fillna(df.median(numeric_only=True))

    # виправляємо помилку в назві колонки (якщо є опечатка)
    df = df.rename(columns={
    'reamining_contract': 'remaining_contract'
})
    
    # Розділення на ознаки та цільову змінну
    X = df.drop('churn', axis=1)  # всі ознаки
    y = df['churn']               # ціль (відтік)

    # Розділення на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,        # 20% на тест
        random_state=42       # для відтворюваності
    )

    # Масштабування ознак
    scaler = StandardScaler()  # створюємо scaler

    # навчаємо scaler тільки на train
    X_train_scaled = scaler.fit_transform(X_train)

    # застосовуємо до test
    X_test_scaled = scaler.transform(X_test)

    # Повертаємо результат
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns