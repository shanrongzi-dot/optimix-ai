.PHONY: test lint run

test:
	pytest

lint:
	ruff check .
	ruff format --check .

run:
	uvicorn app:app --host 0.0.0.0 --port 8000
