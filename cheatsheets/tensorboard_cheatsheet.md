# TensorBoard Cheatsheet

## Start TensorBoard

Colab:

```python
%load_ext tensorboard
%tensorboard --logdir runs/tensorboard
```

Local:

```bash
tensorboard --logdir runs/tensorboard
```

## What to Inspect

- `train/batch_loss`: noisy but useful for spotting explosions.
- `train/epoch_loss`: smoother training summary.
- `eval/loss`: whether generalization improves.
- `eval/accuracy`: final task metric over time.
- `train/learning_rate`: confirms the configured LR.

## Useful Questions

- Does loss decrease?
- Does eval accuracy improve?
- Is the curve unstable or exploding?
- Did the alternative config improve only the final value, or also the curve?
- Are two runs comparable, or did more than one variable change?
