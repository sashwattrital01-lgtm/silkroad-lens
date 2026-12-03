PYTHON ?= python
export PYTHONPATH := src

.PHONY: setup pipeline report app test lint clean

setup:
	$(PYTHON) -m pip install -e ".[dev,report]"

pipeline:
	$(PYTHON) -m silkroad_lens.pipeline --config configs/base.yaml

report:
	$(PYTHON) -m silkroad_lens.reporting --config configs/base.yaml

app:
	$(PYTHON) -m streamlit run src/silkroad_lens/app.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf reports/forecasts.parquet reports/latest_forecast.parquet reports/*.csv reports/*.json reports/*.pdf reports/figures/*.png
