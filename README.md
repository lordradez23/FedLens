# FedLens

```
         [C1] ········ [C2] ········ [C3]
           \               |               /
            \              |              /
    ·······  \             |             /  ·······
   ·          \            |            /          ·
   ·  client   \           |           /   client  ·
   ·            \          |          /            ·
    ·······      \         |         /      ·······
                  \        |        /
                   \       |       /
               ╔═══╧═══════╧═══════╧═══╗
               ║       GLOBAL MODEL    ║
               ╚═══════════╤═══════════╝
                           │
               ┌───────────▼───────────┐
               │                       │
               │   ◉  F e d L e n s   │
               │                       │
               └───────────┬───────────┘
                           │
             ┌─────────────┼─────────────┐
             │             │             │
             ▼             ▼             ▼
          [SHAP]       [MATRIX]      [PRIVACY]
```

**FedLens** — Open-source explainability toolkit for Federated Learning models, built with PyTorch & SHAP.
Per-client SHAP visualizations, real confusion matrices, aggregation impact analysis, and differential privacy auditing — all returned as embeddable image buffers.

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Quickstart](#quickstart)
- [API Reference](#api-reference)
- [Architecture Overview](#architecture-overview)
- [Running Tests](#running-tests)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Features

- **Client Model Explanation** — SHAP `GradientExplainer` visualizations per client model, returned as a `BytesIO` PNG buffer ready for APIs or notebooks
- **Global Model Explanation** — SHAP summary plot + real confusion matrix computed from live model inference
- **Aggregation Impact Analysis** — Side-by-side SHAP summaries and accuracy bar chart comparing pre- and post-aggregation global model states
- **Privacy Impact Analysis** — Feature-level mean absolute SHAP difference between an original and differentially private model, with a text summary
- **Embed-friendly** — All outputs are `BytesIO` buffers; no temp files written to disk
- **Reproducible** — Tests use a fixed `torch.manual_seed` for consistent results across runs

---

## Tech Stack

| Layer | Library |
|---|---|
| Models & tensors | PyTorch >= 1.8 |
| Feature attribution | SHAP >= 0.39.0 |
| Visualization | Matplotlib >= 3.0 |
| Metrics | scikit-learn |
| Array ops | NumPy |
| Test data | torchvision (MNIST) |
| Packaging | setuptools, pyproject.toml |

---

## Quickstart

**Requirements:** Python 3.9+, pip

### 1) Install

```bash
pip install -i https://test.pypi.org/simple/ fedlens
```

Or install from source:

```bash
git clone https://github.com/lordradez23/FedLens.git
cd FedLens
pip install -e .
```

### 2) Basic usage

```python
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from fedlens import FedLens

# Define a simple model
model = nn.Linear(10, 2)

# Build a DataLoader
x = torch.randn(100, 10)
y = torch.randint(0, 2, (100,))
data_loader = DataLoader(TensorDataset(x, y), batch_size=10)

fedlens = FedLens(
    device=torch.device('cpu'),
    global_model=model,
    data_loader=data_loader,
)

# Explain a client model
client_model = nn.Linear(10, 2)
shap_buf, (shap_values, test_images) = fedlens.explain_client_model(client_model)

# Explain the global model + confusion matrix
conf_matrix_buf, shap_buf, _ = fedlens.explain_global_model()

# Compare pre- vs post-aggregation
pre_state_dict = copy.deepcopy(model.state_dict())
post_state_dict = model.state_dict()
plot_buf = fedlens.explain_aggregation(pre_state_dict, post_state_dict)

# Audit differential privacy impact
private_model = copy.deepcopy(model)
for param in private_model.parameters():
    param.data += torch.randn_like(param) * 0.1
summary_text, plot_buf = fedlens.explain_privacy_impact(
    model, private_model, privacy_params={'noise_level': 0.1}
)
```

---

## API Reference

### `FedLens(device, global_model, data_loader)`

Initializes the explainer.

| Parameter | Type | Description |
|---|---|---|
| `device` | `torch.device` | CPU or CUDA device |
| `global_model` | `nn.Module` | The federated global model |
| `data_loader` | `DataLoader` | Shared data loader yielding `(inputs, labels)` |

---

### `explain_client_model(model, num_background=50, num_test_images=14)`

Generates a SHAP image plot for a client model.

**Returns:** `(BytesIO, (shap_numpy, test_numpy))`

---

### `explain_global_model(num_background=50, num_test_images=14)`

Runs inference on the global model and produces a real confusion matrix alongside a SHAP summary plot.

**Returns:** `(conf_matrix_buf: BytesIO, shap_buf: BytesIO, (shap_numpy, test_numpy))`

---

### `explain_aggregation(pre_aggregated_state, post_aggregated_state, num_background=50, num_features=10)`

Loads pre- and post-aggregation state dicts into deep copies of the global model, computes SHAP summaries and accuracy for each, and renders a combined comparison figure.

| Parameter | Type | Description |
|---|---|---|
| `pre_aggregated_state` | `dict` | State dict of the global model before aggregation |
| `post_aggregated_state` | `dict` | State dict of the global model after aggregation |
| `num_background` | `int` | Number of background samples for the SHAP explainer (default: 50) |
| `num_features` | `int` | Number of top features to display in the summary plot (default: 10) |

**Returns:** `BytesIO`

---

### `explain_privacy_impact(model, private_model, privacy_params, num_test_images=50)`

Computes mean absolute SHAP value differences between an original and a differentially private model at the feature level.

| Parameter | Type | Description |
|---|---|---|
| `model` | `nn.Module` | The original model before applying differential privacy |
| `private_model` | `nn.Module` | The model after applying differential privacy |
| `privacy_params` | `dict` | Expects optional key `noise_level` for display in the summary |
| `num_test_images` | `int` | Number of samples to use for SHAP explanations (default: 50) |

**Returns:** `(summary_text: str, plot_buf: BytesIO)`

---

## Architecture Overview

```
FedLens/
├── fedlens/
│   ├── __init__.py          # Exports FedLens as the public API
│   └── fedlens.py           # All explanation workflows + private helpers
├── tests/
│   ├── __init__.py
│   └── test_federatedxai.py # Integration-style tests using MNIST
├── setup.py                 # Package metadata + runtime dependencies
├── pyproject.toml           # Build backend config
└── README.md
```

**Flow for every workflow:**

```
DataLoader → background/test split → GradientExplainer
    → shap_values → _to_image_arrays → Matplotlib figure
        → BytesIO buffer (returned to caller)
```

All four public methods follow this pattern. Raw SHAP arrays are also returned from `explain_client_model` and `explain_global_model` for downstream analysis.

**Private helpers:**

| Helper | Purpose |
|---|---|
| `_to_image_arrays` | Converts NCHW tensors to HWC NumPy arrays for SHAP image plots |
| `_capture_shap_summary_plot` | Captures the figure opened internally by `shap.summary_plot` via `plt.gcf()` |
| `_evaluate_aggregation` | Runs inference for pre/post models and returns accuracy + predictions |

---

## Running Tests

Tests use MNIST (auto-downloaded on first run) and write output PNGs to `./test_outputs/`.

```bash
pip install -e .
python -m pytest tests/
```

Expected output files after a passing run:

```
test_outputs/
├── client_model_shap.png
├── global_model_conf_matrix.png
├── global_model_shap.png
├── aggregation_shap.png
└── privacy_impact_shap.png
```

---

## Roadmap

- [ ] Support for frameworks beyond PyTorch (TensorFlow, JAX)
- [ ] Interactive HTML visualizations (Plotly / SHAP JS)
- [ ] Improved error handling and input validation
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Support for tabular and text modalities (not just image/NCHW)

---

## Contributing

Contributions are welcome. Please open an issue first to discuss what you'd like to change, then submit a pull request.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes
4. Open a pull request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
