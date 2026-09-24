FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the FAISS index at image build time (local embeddings only, no API
# key needed for this step) so the container is ready to serve immediately.
RUN python -m src.ingest

EXPOSE 8000

# GOOGLE_API_KEY must be supplied at `docker run` time, e.g.:
#   docker run -p 8000:8000 --env-file .env telecom-rag-assistant
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
