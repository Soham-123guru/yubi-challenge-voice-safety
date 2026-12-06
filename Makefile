.PHONY: run test bench serve docker-build docker-run clean

PYTHON ?= python3

run:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v
	PYTHONPATH=src $(PYTHON) -m voice_audit.cli benchmark --calls 100000 --workers 4 --output reports/audit-summary.json

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

bench:
	PYTHONPATH=src $(PYTHON) -m voice_audit.cli benchmark --calls 100000 --workers 4 --output reports/audit-summary.json

serve:
	PYTHONPATH=src $(PYTHON) -m voice_audit.cli serve --host 0.0.0.0 --port 8080

docker-build:
	docker build -t yubi-voice-safety-audit:1.0.0 .

docker-run:
	docker run --rm yubi-voice-safety-audit:1.0.0

clean:
	rm -rf reports/ __pycache__/ .pytest_cache/
