# ML Debugging Checklist

## 1. Data

Check:

- `X.shape` and `y.shape`
- image value range, mean, and std
- sample labels and label distribution
- whether labels match images
- whether train and test transforms are sensible

## 2. Loss

If loss does not fall:

- lower or raise the learning rate deliberately
- confirm `loss.backward()` runs
- confirm `optimizer.step()` runs
- confirm `optimizer.zero_grad()` runs once per step
- confirm model and tensors are on the same device

## 3. One-Batch Sanity Check

Run:

```bash
python -m src.overfit_one_batch --config configs/baseline.yaml --steps 200
```

Expected: batch accuracy should get close to 1.0. If it does not, debug the training loop before changing the architecture.

## 4. Evaluation

Check:

- `model.eval()` during evaluation
- `torch.no_grad()` during evaluation
- `argmax(dim=1)` for class predictions
- metrics divided by number of examples, not number of batches
- train and test loaders are not mixed up

## 5. Experiment Design

Bad comparison:

```text
I changed learning rate, model, batch size, and epochs. Accuracy improved.
```

Good comparison:

```text
Hypothesis: a wider MLP improves accuracy.
Change: hidden_sizes [128, 64] -> [256, 128].
Everything else: unchanged.
Result: compare final_test_accuracy and TensorBoard curves.
```

## 6. Reproducibility

Record:

- config path
- command
- seed
- model
- learning rate
- batch size
- final metrics
- TensorBoard log directory
- short conclusion
