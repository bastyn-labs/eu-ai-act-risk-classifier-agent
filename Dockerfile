FROM python:3.12-slim

WORKDIR /app

RUN pip install uv

COPY pyproject.toml uv.lock ./
RUN uv export --no-hashes -o requirements.txt && \
    uv pip install --system --no-cache -r requirements.txt

COPY app.py .

ENV PORT=8080
CMD uvicorn app:app --host 0.0.0.0 --port $PORT
