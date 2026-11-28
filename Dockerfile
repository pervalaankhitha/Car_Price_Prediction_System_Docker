
# 1. Use lightweight Python image
FROM python:3.11-slim

# 2. Set working directory inside container
WORKDIR /app

# 3. Copy requirements file
COPY requirements.txt .

# 4. Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy Streamlit application and source modules
COPY app.py .
COPY src/ src/

# 6. Copy dataset
COPY Data/ Data/

# 7. Copy trained best model
COPY models/final_car_price_model.pkl models/final_car_price_model.pkl

# 8. Expose Streamlit port
EXPOSE 8501

# 9. Health check
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# 10. Run Streamlit application
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
