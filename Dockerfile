FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create default model directory
RUN mkdir -p /app/models

EXPOSE 8080

ENTRYPOINT ["python", "scripts/serve.py"]
CMD ["--model-path", "/app/models", "--host", "0.0.0.0", "--port", "8080"]
