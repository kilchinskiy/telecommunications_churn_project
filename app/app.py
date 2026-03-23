# Імпорт бібліотек
import streamlit as st  # бібліотека для створення веб-інтерфейсу
import pandas as pd     # бібліотека для роботи з даними (таблиці)
import joblib           # бібліотека для завантаження збереженої моделі


# Завантаження моделі і scaler
model = joblib.load('models/model.pkl')     # завантажуємо навчену модель
scaler = joblib.load('models/scaler.pkl')   # завантажуємо scaler для нормалізації


# Інтерфейс користувача
st.title("📊 Churn Prediction App")  # заголовок додатку

st.write("Введіть дані клієнта:")   # опис для користувача


# Поля для введення даних

# числові поля (float)
remaining_contract = st.number_input("Remaining Contract", 0.0, 2.0, 0.5)  # залишок контракту
download_avg = st.number_input("Download Avg", 0.0, 50.0, 10.0)            # середнє скачування
upload_avg = st.number_input("Upload Avg", 0.0, 50.0, 5.0)                 # середнє завантаження
subscription_age = st.number_input("Subscription Age", 0.0, 20.0, 5.0)     # тривалість підписки
bill_avg = st.number_input("Bill Avg", 0.0, 100.0, 20.0)                   # середній чек

# категоріальні поля (0 або 1)
is_tv = st.selectbox("TV Subscriber", [0,1])               # чи є TV підписка
is_movie = st.selectbox("Movie Package", [0,1])            # чи є пакет фільмів
service_failures = st.number_input("Service Failures", 0, 10, 0)  # кількість збоїв
download_limit = st.selectbox("Download Over Limit", [0,1])       # перевищення ліміту

# Кнопка прогнозу
if st.button("Predict"):

    
    # Формування DataFrame

    # створюємо таблицю з одного рядка (дані клієнта)
    data = pd.DataFrame([[
        is_tv,
        is_movie,
        subscription_age,
        bill_avg,
        remaining_contract,
        service_failures,
        download_avg,
        upload_avg,
        download_limit
    ]], columns=[
        'is_tv_subscriber',
        'is_movie_package_subscriber',
        'subscription_age',
        'bill_avg',
        'remaining_contract',
        'service_failure_count',
        'download_avg',
        'upload_avg',
        'download_over_limit'
    ])

    
    # Масштабування даних
    data_scaled = scaler.transform(data)  # нормалізуємо дані так само, як при навчанні


    # Прогноз моделі
    prediction = model.predict(data_scaled)[0]         # прогноз (0 або 1)
    proba = model.predict_proba(data_scaled)[0][1]     # ймовірність відтоку


    # Виведення результату
    if prediction == 1:
        st.error(f" Високий ризик відтоку ({proba*100:.2f}%)")  # якщо клієнт піде
    else:
        st.success(f" Низький ризик ({proba*100:.2f}%)")        # якщо залишиться