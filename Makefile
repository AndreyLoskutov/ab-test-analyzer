.PHONY: install test app notebook lint clean

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short

app:
	streamlit run app/streamlit_app.py

notebook:
	python -m notebook notebooks/01_abtest_landing_page_analysis.ipynb

lint:
	ruff check src/ tests/ app/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
