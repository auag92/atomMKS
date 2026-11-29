# tests/legacy/ documents the 2024 package's behaviour and needs the `legacy` extra
# (uv run --extra legacy pytest tests/legacy). It is skipped in the default run.
collect_ignore = ["legacy"]
