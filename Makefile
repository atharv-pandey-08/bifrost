.PHONY: data tune eval

# Where the raw Goodreads files are, and where the data goes.
RAW_DIR ?= data/raw
OUT_DIR ?= data
# Reports on the real data go in results/. A run with another OUT_DIR keeps its
# reports next to its data, so a sample run can't replace the real ones.
ifeq ($(OUT_DIR),data)
RESULTS ?= results
else
RESULTS ?= $(OUT_DIR)
endif

# Raw files to the train, validation and test split, plus the data report.
data:
	uv run python -m bifrost.data.pipeline --raw "$(RAW_DIR)" --out "$(OUT_DIR)" --report "$(RESULTS)/data_stats.md"

# Tries item-kNN settings on a sample of validation readers.
tune:
	uv run python -m bifrost.eval.tune --data "$(OUT_DIR)" --results "$(RESULTS)"

# Scores every model, and writes the report and the README chart.
eval:
	uv run python -m bifrost.eval.run --data "$(OUT_DIR)" --results "$(RESULTS)"
