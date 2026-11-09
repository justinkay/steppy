# Comparison reference

`movebench_results.py` preserves the frozen seven-method comparison adapter; its source hash is recorded in `reference/provenance.json`. It is not imported by the model, trainer, validator, or full evaluator. The offline normalizer exporter uses its checked `read_metric_scores` function in the original comparison environment and requires only no-move records. Production aggregation consumes the exported, hashed no-move artifact.
