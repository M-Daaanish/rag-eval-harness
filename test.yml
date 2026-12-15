PYTHON ?= python3
export PYTHONPATH := src

PLAYWRIGHT_REPO   := $(shell PYTHONPATH=src $(PYTHON) -c "from rag_eval import config; print(config.PLAYWRIGHT_REPO)")
PLAYWRIGHT_COMMIT := $(shell PYTHONPATH=src $(PYTHON) -c "from rag_eval import config; print(config.PLAYWRIGHT_COMMIT)")

.PHONY: help fetch-docs corpus chunks index build retrieval answers judge eval calibrate test clean

help:  ## show this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

fetch-docs:  ## download the Playwright docs at the pinned commit (once)
	git clone --filter=blob:none --no-checkout $(PLAYWRIGHT_REPO) third_party/playwright
	cd third_party/playwright && git sparse-checkout set docs/src && git checkout $(PLAYWRIGHT_COMMIT)

corpus:  ## clean the docs into build/corpus
	$(PYTHON) -m rag_eval corpus

chunks: corpus  ## cut the corpus into chunks
	$(PYTHON) -m rag_eval chunk

index: chunks  ## embed the chunks (needs Ollama running)
	$(PYTHON) -m rag_eval index

build: index  ## corpus -> chunks -> index in one go

retrieval:  ## score retrieval on the golden set (needs Ollama)
	$(PYTHON) -m rag_eval eval-retrieval

answers:  ## answer all 40 golden questions into results/answers.csv (needs Ollama)
	$(PYTHON) -m rag_eval answers

judge:  ## grade results/answers.csv with a local model (needs Ollama)
	$(PYTHON) -m rag_eval judge --answers results/answers.csv

eval: retrieval answers judge  ## retrieval score, answers, and judging in one go

calibrate:  ## check the judge against the human labels in data/answers_labeled.csv
	$(PYTHON) -m rag_eval judge

test:  ## run the unit and end-to-end tests (no Ollama needed)
	$(PYTHON) -m pytest -q

clean:  ## delete generated files (build/ and results/)
	rm -rf build results .pytest_cache