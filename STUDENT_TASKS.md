# Student Tasks

## 1. Run the Baseline

```bash
python -m src.train --config configs/baseline.yaml
```

Record the final test accuracy and the path to `runs/runs.csv`.

## 2. Change Exactly One Thing

Choose one:

- `configs/cnn.yaml`
- `configs/mlp_wide.yaml`
- `configs/lr_high.yaml`
- `configs/lr_low.yaml`

Run it and do not change anything else.

## 3. Compare with Baseline

Open the experiment log:

```python
import pandas as pd
pd.read_csv("runs/runs.csv")
```

Compare `final_test_accuracy`, `final_test_loss`, and `duration_seconds`.

## 4. Open TensorBoard

```python
%load_ext tensorboard
%tensorboard --logdir runs/tensorboard
```

Inspect training loss, evaluation loss, and evaluation accuracy.

## 5. Run One Broken Case

```bash
python -m src.debug_lab --bug wrong_lr --steps 30
```

Optional:

```bash
python -m src.debug_lab --bug shuffled_labels --steps 30
```

## 6. Run Overfit-One-Batch

```bash
python -m src.overfit_one_batch --config configs/baseline.yaml --steps 200
```

Check whether batch accuracy gets close to 1.0.

## Reflection Questions

- What changed between your run and the baseline?
- Did the change improve final accuracy?
- Did it change training stability?
- Would you trust this result from a single seed?
- What would you try next?
- If the model does not learn, what is the first sanity check?
