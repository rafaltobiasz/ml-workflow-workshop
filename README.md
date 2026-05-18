# ML Workflow Workshop

Materiały do 2-godzinnego warsztatu: od działającego notebooka do powtarzalnego eksperymentu ML.

Główna ścieżka jest przygotowana pod Google Colab, ale działa też lokalnie. Projekt używa PyTorch, FashionMNIST, prostych plików YAML, logu CSV i TensorBoard.

## Cele warsztatu

Po warsztacie uczestnik powinien umieć:

- uruchomić baseline i zapisać wynik,
- zmienić dokładnie jedną rzecz w eksperymencie,
- porównać runy w `runs/runs.csv`,
- obejrzeć krzywe treningu w TensorBoard,
- uruchomić podstawowe sanity checki,
- przejść od eksperymentu notebookowego do `config + train.py`.

## Quickstart w Colabie

1. Otwórz `notebooks/ml_workflow_workshop_student.ipynb` w Colabie.
2. Wykonaj sekcję setupu: sklonuj repo albo rozpakuj ZIP.
3. Zainstaluj zależności:

```bash
pip install -r requirements.txt
```

4. Uruchom baseline:

```bash
python -m src.train --config configs/baseline.yaml
```

Notebook zawiera gotowe komórki z `!python ...`, `%load_ext tensorboard` i `%tensorboard --logdir runs/tensorboard`.

## Quickstart lokalnie

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train --config configs/baseline.yaml
```

FashionMNIST pobiera się automatycznie do `data/`. Jeśli środowisko nie ma internetu, pierwsze uruchomienie nie pobierze datasetu.

## Uruchamianie eksperymentów

Baseline:

```bash
python -m src.train --config configs/baseline.yaml
```

Alternatywny model:

```bash
python -m src.train --config configs/cnn.yaml
```

Inne małe zmiany:

```bash
python -m src.train --config configs/mlp_wide.yaml
python -m src.train --config configs/lr_high.yaml
python -m src.train --config configs/lr_low.yaml
```

Szybki smoke test:

```bash
python -m src.train --config configs/smoke_test.yaml
```

## Log eksperymentów

Każdy run dopisuje wiersz do:

```text
runs/runs.csv
```

W notebooku można go obejrzeć tak:

```python
import pandas as pd
pd.read_csv("runs/runs.csv")
```

Log zawiera m.in. nazwę runu, config, model, dataset, learning rate, batch size, epoki, seed, device, finalne metryki, czas i timestamp.

## TensorBoard

Trening domyślnie zapisuje TensorBoard do:

```text
runs/tensorboard/<run_name_z_timestampem>
```

Lokalnie:

```bash
tensorboard --logdir runs/tensorboard
```

W Colabie:

```python
%load_ext tensorboard
%tensorboard --logdir runs/tensorboard
```

Najważniejsze wykresy: `train/batch_loss`, `train/epoch_loss`, `eval/loss`, `eval/accuracy`, `train/learning_rate`.

## Debug lab

Krótkie przypadki zepsutego treningu:

```bash
python -m src.debug_lab --bug normal --steps 30
python -m src.debug_lab --bug wrong_lr --steps 30
python -m src.debug_lab --bug shuffled_labels --steps 30
python -m src.debug_lab --bug no_zero_grad --steps 30
python -m src.debug_lab --bug eval_mode --steps 30
```

Każdy tryb drukuje oczekiwany symptom, stratę treningową, krótką ewaluację i hint.

## Overfit One Batch

Sanity check: model powinien umieć przeuczyć się na jednym batchu.

```bash
python -m src.overfit_one_batch --config configs/baseline.yaml --steps 200
```

Jeśli accuracy na jednym batchu nie zbliża się do 1.0, najpierw sprawdź etykiety, learning rate, loss, output shape i kroki optymalizatora.

## Struktura

```text
configs/      YAML-e z eksperymentami
src/          prosty kod treningu, danych, modeli i debugowania
notebooks/    notebook studencki i solution
cheatsheets/  krótkie materiały pomocnicze
runs/         generowane logi, ignorowane przez git
checkpoints/  generowane checkpointy, ignorowane przez git
```
