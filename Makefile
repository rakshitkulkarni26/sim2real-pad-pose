# Shortcuts. Run inside Ubuntu (WSL2) from the project folder:  make <target>
.PHONY: setup test lint targets demo calibrate gtpose

setup:      ## create the Python environment and install the project
	python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -e ".[dev]"

test:       ## run all tests
	pytest -q

lint:       ## style and error checks
	ruff check . && ruff format --check .

targets:    ## printable PDFs -> outputs/targets
	padpose targets

demo:       ## fake photos with known pose -> outputs/demo
	padpose demo

calibrate:  ## your photos of the A4 board in data/raw/calib -> outputs/calib/camera.yaml
	padpose calibrate

gtpose:     ## your photos of the A3 pad in data/raw/real -> outputs/gtpose
	padpose gtpose
