# AI305 used-cars API: FastAPI app serving the best regression and classification models
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# install dependencies first so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code needed to load the pipelines, the API, and the two deployed models
COPY src/ src/
COPY app/ app/
COPY models/best_regressor.joblib models/best_regressor.json \
     models/best_classifier_gear_type.joblib models/best_classifier_gear_type.json models/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
