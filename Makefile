.PHONY: data train eval serve

# Where the raw Goodreads files are, and where the results go.
RAW_DIR ?= data/raw
OUT_DIR ?= data

data:
	uv run python -m bifrost.data.pipeline --raw "$(RAW_DIR)" --out "$(OUT_DIR)"

train:
	@echo "TODO: train"

eval:
	@echo "TODO: eval"

serve:
	@echo "TODO: serve"
