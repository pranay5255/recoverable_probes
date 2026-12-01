.PHONY: sync test doctor

sync:
	uv sync --locked --extra cpu-model

test:
	uv run --locked --extra cpu-model pytest -q -p no:cacheprovider

doctor:
	uv run --locked lrr doctor --config configs/smoke.yaml --run-id lrr-batched-smoke
