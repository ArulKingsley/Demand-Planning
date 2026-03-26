.PHONY: install backend frontend dev mlflow test clean

install:
	pip install -r requirements.txt
	cd frontend && npm install

backend:
	uvicorn backend.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dev:
	$(MAKE) backend &
	$(MAKE) frontend &
	wait

mlflow:
	mlflow ui --port 5000

test:
	pytest -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/
