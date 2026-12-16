FROM public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /app

COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt \
    && pip install --no-cache-dir --no-deps lightweight-mmm==0.1.9

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
