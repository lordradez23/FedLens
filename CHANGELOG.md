# Changelog

All notable changes to FedLens will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [0.0.1] - 2024-01-01

### Added

- `FedLens` class with four public explanation workflows
- `explain_client_model` — per-client SHAP GradientExplainer image plot
- `explain_global_model` — global model SHAP plot + real confusion matrix from live inference
- `explain_aggregation` — pre/post aggregation SHAP summary and accuracy comparison
- `explain_privacy_impact` — feature-level mean absolute SHAP diff between original and private model
- Private helpers: `_to_image_arrays`, `_capture_shap_summary_plot`, `_evaluate_aggregation`
- Integration test suite using MNIST with fixed `torch.manual_seed(42)`
- All outputs returned as `BytesIO` buffers — no temp files written to disk

### Fixed

- Replaced fake `np.zeros((2, 2))` confusion matrix with real inference-based `confusion_matrix()`
- Fixed `_capture_shap_summary_plot` to use `plt.gcf()` after `shap.summary_plot()` instead of a pre-created orphaned figure
- Replaced `torch.no_grad()` with `torch.inference_mode()` for evaluation passes
- Fixed `open('README.md')` resource leak in `setup.py` using a `with` block with explicit `utf-8` encoding
- Added missing `scikit-learn` and `torchvision` to `install_requires` in `setup.py`
- Wrapped `plot_buffer` in `try/finally` in `explain_privacy_impact` to prevent resource leak

### Changed

- Renamed package from `explainablefl` to `fedlens`
- Renamed class from `FederatedXAI` to `FedLens`
- Extracted accuracy evaluation into `_evaluate_aggregation` private helper to reduce method fan-out
- Split chained `np.swapaxes` expressions into named intermediate steps via `_to_image_arrays`
