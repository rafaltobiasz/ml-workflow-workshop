#!/usr/bin/env bash
set -euo pipefail

python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/cnn.yaml
python - <<'PY'
import pandas as pd
runs = pd.read_csv('runs/runs.csv')
print(runs[['run_name', 'model_name', 'learning_rate', 'batch_size', 'final_test_accuracy', 'duration_seconds']].tail())
PY
