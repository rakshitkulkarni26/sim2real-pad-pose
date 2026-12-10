# Shortcuts. Run inside Ubuntu (WSL2) from the project folder:  make <target>
.PHONY: setup test lint targets demo calibrate gtpose blender render-test export preview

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

blender:    ## once: install BlenderProc and download Blender
	pip install blenderproc && blenderproc quickstart

render-test: ## 5 scenes (20 images) to check everything works
	padpose synth prepare && blenderproc run scripts/render_pads.py outputs/synth/setup/setup.json outputs/synth/hdf5 --scenes 5

export:     ## renders -> images, depth, masks, labels.jsonl
	padpose synth export

preview:    ## contact sheet + statistics of the dataset
	padpose synth preview
