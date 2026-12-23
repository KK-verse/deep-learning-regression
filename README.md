# Deep Learning Regression · Power Plant Output Prediction

A PyTorch feedforward artificial neural network (ANN) that predicts the hourly electrical power output of a combined-cycle power plant from four sensor measurements.

## Dataset

| Feature | Description |
| --- | --- |
| AT | Ambient temperature (°C) |
| V | Exhaust vacuum (cm Hg) |
| AP | Ambient pressure (mbar) |
| RH | Relative humidity (%) |
| PE | Target: net hourly electrical power output (MW) |

- 9,568 observations; four numerical predictors and one continuous target.
- No missing values in the included CSV.

**Source and attribution:** P. Tüfekci and H. Kaya (2014), [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N), UCI Machine Learning Repository. [Dataset page](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included `powerplant_data.csv` is a CSV-format copy of Sheet5 of the source workbook; its values and row order were checked against the original download.

## Method

1. Separate `PE` from the predictor columns.
2. Split the data 80/20 with `random_state=42`.
3. Fit a `StandardScaler` on the training features and apply it to both splits.
4. Convert the data to float32 PyTorch tensors and use mini-batches of 32.
5. Train for 100 epochs using Adam and mean squared error (MSE).
6. Save the best model based on validation loss to a generated local checkpoint, reload it, and evaluate.

## Neural network

```text
Input (4)
  → Linear (6) → ReLU
  → Linear (6) → ReLU
  → Linear (1)
  → Predicted PE
```

The output layer is linear because this is continuous-value regression.

## Evaluation

The notebook plots training and validation losses, computes training/test MSE and reports the coefficient of determination (R²).

| Metric | Verification run |
| --- | ---: |
| Training MSE | 18.8940 MW² |
| Test MSE | 17.4089 MW² |
| Test R² | 0.9392 |

Verified in Python 3.12 with PyTorch 2.7.1 (CPU), by executing all nonempty notebook code cells in order in an isolated IPython process. The execution environment did not permit Jupyter kernel transport.

**Limitation:** The original implementation uses the held-out test split as the validation set for checkpoint selection. Its reported test results are therefore not a fully independent estimate of generalization. The existing approach is preserved for this learning project.

Model initialization and batch shuffling are not seeded, so retraining can yield different metrics.

## Run locally

Use Python 3.12 and a terminal from a folder where you want to clone the project.

```bash
git clone https://github.com/KK-verse/deep-learning-regression.git
cd deep-learning-regression
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute ann_regression.ipynb --output ann_regression.executed.ipynb
```

For interactive use, install JupyterLab (`python -m pip install jupyterlab`), start it with `jupyter lab`, open the notebook, and run all cells from top to bottom. The CSV must stay next to the notebook. Training generates `best_model.pt` locally; checkpoints are intentionally excluded from version control.

## Files

- `ann_regression.ipynb` — original ANN training and evaluation workflow.
- `powerplant_data.csv` — attributed UCI dataset.
- `requirements.txt` — Python dependencies.
- `.gitignore` — local environments, caches, and checkpoints.
