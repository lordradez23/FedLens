# Contributing to FedLens

Thank you for considering contributing to FedLens. This document outlines the process for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork locally

```bash
git clone https://github.com/<your-username>/FedLens.git
cd FedLens
```

3. Install the package in editable mode with all dependencies

```bash
pip install -e .
```

4. Create a feature branch

```bash
git checkout -b feature/your-feature-name
```

## Development Guidelines

- Follow the existing code style — no unnecessary comments, keep methods focused
- All public methods must have a docstring with Parameters and Returns sections
- Do not break existing method signatures without a deprecation path
- Keep all outputs as `BytesIO` buffers — do not write temp files to disk

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests use MNIST which is auto-downloaded on first run. Output PNGs are written to `./test_outputs/`.

## Submitting a Pull Request

1. Ensure all tests pass
2. Open a pull request against `main`
3. Describe what the PR changes and why
4. Reference any related issues

## Reporting Issues

Open an issue on GitHub with:

- A clear description of the problem
- Steps to reproduce
- Expected vs actual behaviour
- Python version and relevant dependency versions
