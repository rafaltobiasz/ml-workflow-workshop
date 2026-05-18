# Workflow Summary

## Conceptual Ladder

Colab:

> I want a safe shared environment where everyone can run the same code.

CSV/JSONL:

> I want a minimal record of what I ran and what result I got.

TensorBoard:

> I want to see whether training behaves sensibly over time.

Repo + config:

> I want to be able to repeat the experiment later.

Debugging checklist:

> I want to know what to check when the model does not learn.

## Minimal Workflow

1. Pick or create a config.
2. Run training with `python -m src.train --config configs/...`.
3. Check `runs/runs.csv`.
4. Inspect TensorBoard curves.
5. Write a short conclusion.
6. Change exactly one thing for the next run.

## Final Checklist

- command saved
- config saved
- seed recorded
- metrics logged
- curves inspected
- checkpoint written
- conclusion written
