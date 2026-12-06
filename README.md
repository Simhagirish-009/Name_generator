# Character-level name generator

Generates names from a starter character or sequence (e.g. `pr` -> `Priklia`).

| File | What it is |
|---|---|
| `name_generator.ipynb` | Training notebook (already executed; outputs included) |
| `model/name_model.npz` | Saved model: weights, context length, vocabulary |
| `results/loss_results.json` | Train/validation loss, perplexity, baselines, per-epoch history |
| `results/loss_curve.png` | Loss curves |
| `results/samples.txt` | Ten generated samples |
| `names.txt` | Training data (603 names, whitespace-separated) |

## Results

| | loss (nats/char) | perplexity |
|---|---|---|
| Train (best checkpoint, epoch 49) | 2.021 | 7.54 |
| Validation (best checkpoint) | 2.208 | 9.10 |
| Bigram baseline (validation) | 2.474 | 11.87 |
| Uniform guess | 3.296 | 27.00 |

## Model

MLP language model: previous 4 characters -> 12-d embeddings -> 64 tanh units -> softmax over 27 symbols (a-z plus `.` end token). 5,215 parameters. Pure NumPy with hand-written backprop (verified against numerical gradients, max relative error ~2e-8), Adam, cosine LR decay, weight decay 0.3, best-validation checkpoint.

## Use

Requires only `numpy` (and `matplotlib` to re-run the notebook). Run the notebook from this folder, or load the model directly using `load_model` / `generate` from section 8 of the notebook:

```python
p, itos, block = load_model("model/name_model.npz")
generate(p, itos, block, starter="nav", temperature=0.8)
```

To train on your own list, replace `names.txt` with any whitespace-separated lowercase words and re-run the notebook.

## Caveats

* Training data is a ~600-name list assembled by hand (no dataset was reachable offline), so it is small and culturally mixed.
* The validation set is only 60 names, so small loss differences are noise.
