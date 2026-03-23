# використовуємо офіційний Python образ
FROM python:3.10

# робоча директорія
WORKDIR /app

# копіюємо всі файли проєкту
COPY . .

# встановлюємо залежності
RUN pip install --no-cache-dir -r requirements.txt

# відкриваємо порт для Streamlit
EXPOSE 8501

# команда запуску
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]