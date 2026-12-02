# One image for both the FastAPI service and the Streamlit app.
# docker-compose.yml decides which one each container runs.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install libraries first, so Docker can reuse this layer when only code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Code, trained model, config and tests (the training CSVs and notebook are not needed to serve)
COPY taxi_features.py main.py streamlit_app.py taxi_pipeline.joblib taxi_config.json pytest.ini ./
COPY tests ./tests

# Don't run as root inside the container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8001 8502

# Default: run the API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
