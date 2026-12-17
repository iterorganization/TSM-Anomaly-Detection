# Anomaly Detection Algorithms

[![Build](https://img.shields.io/github/actions/workflow/status/iterorganization/TSM-Anomaly-Detection/python-tests.yml?branch=main&label=Build)](https://github.com/iterorganization/TSM-Anomaly-Detection/actions/workflows/python-tests.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/iterorganization/TSM-Anomaly-Detection/docs.yml?branch=main&label=Docs)](https://iterorganization.github.io/TSM-Anomaly-Detection/)
[![tsmadkit coverage](https://img.shields.io/endpoint?url=https://iterorganization.github.io/TSM-Anomaly-Detection/badges/tsmadkit.json)](tests/unit/tsmadkit)
[![tsmadalg coverage](https://img.shields.io/endpoint?url=https://iterorganization.github.io/TSM-Anomaly-Detection/badges/tsmadalg.json)](tests/unit/tsmadalg)
[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.15-blue?logo=python&logoColor=white)](.github/workflows/python-tests.yml)
[![License: LGPL-3.0](https://img.shields.io/badge/License-LGPL--3.0-ea7233)](COPYING.LESSER)

This repository is used for the development of time-resolved and intershot anomaly detection algorithms for the TSM framework.
The repository contains two main Python packages:

- **`tsmadkit`** (*TSM Anomaly Detection Kit*): a lightweight framework for implementing anomaly detection algorithms with a consistent interface. See `src/tsmadkit/README.md` for details.
- **`tsmadalg`** (*TSM Anomaly Detection Algorithms*): a catalog of anomaly detection algorithms implemented using `tsmadkit`, with a CLI for discovering, scaffolding, and running them. See `src/tsmadalg/README.md` for details.

These algorithms are designed to interface with the main TSM C++ code as standard monitoring applications.

## Repository Structure

Below is a high-level structure of the repository:

```
├── src/
│   ├── tsmadkit/      <- Core framework package
│   └── tsmadalg/      <- Catalog of implemented algorithms
├── docs/              <- Sphinx documentation (HTML and PDF manuals) for tsmadkit/tsmadalg
├── utils/             <- Code for offline postprocessing or building models/configurations
├── tests/
│   ├── unit/          <- Automated unit tests, run with pytest
│   └── integration/   <- Per-algorithm integration test scripts, run on synthetic data
└── examples/          <- Standalone usage examples
```

## Installation

### Setting up the environment

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Installing the packages

Navigate to each package directory and install in editable mode.
**Note:** Install `tsmadkit` first, as `tsmadalg` depends on it.

**Install `tsmadkit`:**

```bash
cd src/tsmadkit/
pip install -e .
```

**Install `tsmadalg`:**

```bash
cd ../tsmadalg/
pip install -e .
```

**Note:** Static analyzers such as Pylance cannot follow the default editable installs.
To let them resolve the packages, install them with `pip install -e . --config-settings editable_mode=compat` instead.

Each package also declares optional dependency extras (e.g. for development or ML model support).
`tsmadalg` declares one extra per algorithm, named after the algorithm (e.g. `pip install -e .[ech_collector]`), and an `algorithms` extra installing the dependencies of every algorithm.
See the package READMEs linked above for the full list.

## Documentation

The documentation of `tsmadkit` and `tsmadalg` is available online at https://iterorganization.github.io/TSM-Anomaly-Detection/.

To build the documentation locally, install [Graphviz](https://graphviz.org/) (e.g. `sudo apt install graphviz`) and the requirements, then run Sphinx from the `docs/` directory:

```bash
cd docs/
pip install -r requirements.txt
make html
```

Open `build/html/index.html` in a browser to view it.

See `docs/README.md` for more details.

## Releasing

The two packages are versioned independently, each from its `_version.py` file, and released with its own tag prefix: `tsmadkit-vX.Y.Z` and `tsmadalg-vX.Y.Z`.
`tsmadalg` depends on a compatible range of `tsmadkit` versions (e.g. `tsmadkit>=0.1,<0.2`), and while versions are `0.x`, a minor bump is a breaking change.

To release:

1. If `tsmadkit` changed since its last release, bump `src/tsmadkit/tsmadkit/_version.py`, commit, and push the tag `tsmadkit-vX.Y.Z`.
   If the change is breaking, also update the `tsmadkit` range in `src/tsmadalg/pyproject.toml`.
2. Bump `src/tsmadalg/tsmadalg/_version.py`, commit, and push the tag `tsmadalg-vX.Y.Z`.

Only `tsmadalg` tags publish a documentation version, and each page lists the `tsmadalg` and `tsmadkit` versions it documents.
The documentation workflow fails, without publishing, if the tag does not match `tsmadalg`'s version or if `tsmadkit` changed since its own release tag.

## Testing

Before running tests, ensure both packages are installed in editable mode with the `dev` extra:

```bash
pip install -e src/tsmadkit[dev]
pip install -e src/tsmadalg[dev]
```

or that `pytest` (and optionally `pytest-cov`) is installed separately.

The algorithm unit tests in `tests/unit/tsmadalg/algorithms/` are skipped unless the algorithm dependencies are installed, e.g. with `pip install -e "src/tsmadalg[dev,algorithms]"`.

### Unit tests

Unit tests for both `tsmadkit` and `tsmadalg` are provided in the `tests/unit/` folder.
Run all of them from the repository root:

```bash
pytest tests
```

Run specific test suites:

```bash
# Run only tsmadkit tests
pytest tests/unit/tsmadkit/

# Run only tsmadalg tests
pytest tests/unit/tsmadalg/

# Run with coverage report
pytest tests/unit/tsmadkit/ --cov=tsmadkit
pytest tests/unit/tsmadalg/ --cov=tsmadalg
```

### Integration tests

The `tests/integration/` folder contains one folder per algorithm, with a script that runs the algorithm on synthetic data and reports its true-positive and false-positive rates.
These scripts are not collected by `pytest`, and need the algorithm's own dependencies, installed with its extra (e.g. `pip install -e "src/tsmadalg[mag_power_supply]"`).
See the README in each folder for requirements and instructions.

## Citation

If you use `tsmadkit` or `tsmadalg` in a scientific publication, please consider citing the following article:

> Paret et al. (2026). [Design and implementation of machine learning-based anomaly detection in the ITER Tokamak Systems Monitor](https://doi.org/10.3389/fphy.2026.1824578). *Frontiers in Physics* 14:1824578.

BibTeX entry:

```bibtex
@article{Paret2026TSM,
  author  = {Paret, Joris and Sammuli, Brian and Costa Pérez, Víctor and Saura, Nathaniel and Hernández Cubo, Laura and Iglesias, Daniel},
  title   = {Design and implementation of machine learning-based anomaly detection in the {ITER} {Tokamak Systems Monitor}},
  journal = {Frontiers in Physics},
  volume  = {14},
  pages   = {1824578},
  year    = {2026},
  doi     = {10.3389/fphy.2026.1824578},
  issn    = {2296-424X}
}
```

## License

The `tsmadkit` and `tsmadalg` packages are released under the [LGPL-3.0 License](COPYING.LESSER).
