.PHONY: data train eval serve

# Where the raw Goodreads files are, and where the results go.
RAW_DIR ?= data/raw
OUT_DIR ?= data
# The report stays next to the data, so a sample run can't replace the real one.
# results/data_stats.md comes from: make data REPORT=results/data_stats.md
REPORT ?= $(OUT_DIR)/data_stats.md

data:
	uv run python -m bifrost.data.pipeline --raw "$(RAW_DIR)" --out "$(OUT_DIR)" --report "$(REPORT)"

train:
	@echo "TODO: train"

eval:
	@echo "TODO: eval"

serve:
	@echo "TODO: serve"
