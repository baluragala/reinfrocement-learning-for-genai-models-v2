# Run from PROJECT/. Override e.g.: make sft CONFIG=configs/default.yaml SFT_STEPS=50
CONFIG ?= configs/default.yaml
PY ?= python
VARIANT ?= dpo
EVAL_VARIANTS ?= base sft dpo

.PHONY: install data sft dpo generate eval gate serve test pipeline clean docker

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m rlgenai.data --config $(CONFIG)

sft: data
	$(PY) -m rlgenai.train_sft --config $(CONFIG)

dpo:
	$(PY) -m rlgenai.train_dpo --config $(CONFIG)

generate:
	for v in $(EVAL_VARIANTS); do $(PY) -m rlgenai.generate --config $(CONFIG) --variant $$v || exit 1; done

eval: generate
	$(PY) -m rlgenai.evaluate --config $(CONFIG) --variants $(EVAL_VARIANTS)

gate:
	$(PY) -m rlgenai.gate --config $(CONFIG) --variant $(VARIANT)

serve:
	RLGENAI_CONFIG=$(CONFIG) RLGENAI_VARIANT=$(VARIANT) uvicorn rlgenai.serve:app --host 0.0.0.0 --port 8000

test:
	$(PY) -m pytest -q

pipeline: sft dpo eval gate

docker:
	docker build -t acme-support-assistant:latest .

clean:
	rm -rf outputs
