<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figs/qshap-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="figs/qshap-logo.png">
    <img src="https://raw.githubusercontent.com/catstats/Q-SHAP/master/figs/qshap-logo.png" width="146" alt="Q-SHAP">
  </picture>
</h1>

<p align="center"><strong>Feature-specific R² for tree ensembles in Python</strong></p>

<p align="center">
  <a href="https://pypi.org/project/qshap/"><img src="https://img.shields.io/pypi/v/qshap" alt="PyPI version"></a>
  <a href="https://pypi.org/project/qshap/#meta"><img src="https://img.shields.io/pypi/pyversions/qshap" alt="Supported Python versions"></a>
  <a href="https://pepy.tech/project/qshap"><img src="https://static.pepy.tech/badge/qshap" alt="Total PyPI downloads"></a>
  <a href="https://github.com/catstats/Q-SHAP/actions/workflows/python-compat.yml"><img src="https://github.com/catstats/Q-SHAP/actions/workflows/python-compat.yml/badge.svg" alt="Python compatibility checks"></a>
  <a href="https://github.com/catstats/Q-SHAP/actions/workflows/python-compat.yml"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fcatstats%2FQ-SHAP%2Fcoverage-badges%2Fpython-badge.json" alt="Python line coverage"></a>
  <a href="https://github.com/catstats/Q-SHAP/actions/workflows/python-compat.yml"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fcatstats%2FQ-SHAP%2Fcoverage-badges%2Fcpp-badge.json" alt="C++ line coverage"></a>
  <a href="https://github.com/catstats/Q-SHAP/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-GPL%20v2-6254bf" alt="License: GPL v2"></a>
  <a href="https://github.com/catstats/Q-SHAP/blob/master/docs/index.rst"><img src="https://img.shields.io/badge/docs-Python-2875cb" alt="Python documentation"></a>
  <a href="https://arxiv.org/abs/2608.24104v2"><img src="https://img.shields.io/badge/arXiv-software%20paper-b02071" alt="Software paper on arXiv"></a>
  <a href="https://doi.org/10.48550/arXiv.2407.03515"><img src="https://img.shields.io/badge/DOI-method%20paper-7341b3" alt="Method paper DOI 10.48550/arXiv.2407.03515"></a>
</p>

<p align="center"><a href="#installation">Install</a> · <a href="#quick-start-with-xgboost">Quick start</a> · <a href="https://github.com/catstats/Q-SHAP/blob/master/docs/api.rst">API</a> · <a href="https://github.com/catstats/Q-SHAP/blob/master/Q-SHAP%20Tutorial.ipynb">Tutorial</a> · <a href="#citation">Cite</a> · <a href="https://github.com/catstats/Q-SHAP_R">R package</a></p>

Q-SHAP uses an exact, polynomial-time Shapley decomposition to measure how much each feature contributes to a tree ensemble’s R².

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figs/california-rsq-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="figs/california-rsq.png">
    <img src="https://raw.githubusercontent.com/catstats/Q-SHAP/master/figs/california-rsq.png" width="840" alt="California housing. Model R² is 0.765 for the fitted XGBoost model. Median income contributes 0.466 and ocean proximity contributes 0.115.">
  </picture>
</p>

In the California housing example, median income and ocean proximity together account for **76% of the fitted model’s R²**. [See the case study](https://arxiv.org/html/2608.24104v2)

The Python package supports **XGBoost**, **LightGBM**, **CatBoost**, and scikit-learn decision tree and gradient boosting regressors.

## Installation

```sh
python -m pip install qshap
```

<details>
<summary>Model extras and Python version compatibility</summary>

Install the model libraries you need with optional extras:

```sh
python -m pip install "qshap[xgboost]"
python -m pip install "qshap[lightgbm]"
python -m pip install "qshap[catboost]"

# Or install all supported boosting backends:
python -m pip install "qshap[all]"
```

qshap 3.1.0 supports Python 3.9-3.15 with `numpy<2.6`. Python 3.15 requires
Numba >=0.68. See the [compatibility record](https://github.com/catstats/Q-SHAP/blob/master/docs/PYTHON_COMPATIBILITY.md)
for the tested environments and backend coverage.

CatBoost 1.2.10 has no Python 3.15 wheel on PyPI at the time of validation.
Use Python 3.14 for its precompiled package, or follow the
[installation guide](https://github.com/catstats/Q-SHAP/blob/master/docs/installation.rst)
for source-build requirements. On Python 3.15, the `[catboost]` and `[all]`
extras can trigger a substantial CatBoost source build. To install only
XGBoost and LightGBM, use `python -m pip install "qshap[xgboost,lightgbm]"`.

</details>

<details>
<summary>Install from local source</summary>

From the Python package source directory:

```sh
python -m pip install .

# Include the model backends needed by your application:
python -m pip install ".[xgboost,lightgbm]"
```

Or, from the directory containing the source archive:

```sh
python -m pip install "./qshap-3.1.0.tar.gz[xgboost,lightgbm]"
```

A local source installation requires a C++17 compiler and matching Python
development headers. See the installation guide for platform-specific steps.

Q-SHAP uses a compiled C++ backend for the core second-order tree calculation
when available. To force the original numba implementation for comparison or
debugging, pass `backend="numba"` to `gazer.loss()` or `gazer.rsq()`.

</details>

## Quick Start with XGBoost

Given a fitted XGBoost regressor `model`, its feature matrix `X`, and observed outcomes `y`, compute and plot the feature contributions.

```python
from qshap import gazer

contributions = gazer(model).rsq(X, y)
print(contributions.summary())
contributions.plot()
```

`rsq()` returns a `qshap_result` with feature names for both global and local
analyses. Use `result.rsq` to access the underlying NumPy vector.

<details>
<summary>Run the full Boston housing example</summary>

```python
from ISLP import load_data
import numpy as np
import xgboost as xgb
from qshap import gazer, vis

boston = load_data("Boston")

# ---- Load Boston Housing from ISLP ----
y = boston["medv"].to_numpy(dtype=np.float64)

# Features = everything except medv
X_df = boston.drop(columns=["medv"])
x = X_df.to_numpy(dtype=np.float64)

feature_names = X_df.columns.to_numpy()

# ---- Fit a XGBoost regressor ----
model = xgb.XGBRegressor(
    max_depth=2,
    n_estimators=50,
    random_state=42,
    learning_rate=0.1,
).fit(X_df, y)

# ---- Obtain feature-specific R^2 using qshap ----
g = gazer(model)

# Return the first tree already stored by gazer
tree = g.get_tree(0)
print(tree)

# Request the global and observation-level decompositions
local_result = g.rsq(x, y, local=True)
print(local_result)
print(local_result.summary())
phi_rsq = local_result.rsq
local_loss = local_result.loss
local_rsq = local_result.local_rsq

# Each column of local_rsq decomposes the corresponding global contribution
np.testing.assert_allclose(local_rsq.sum(axis=0), phi_rsq)


# ---- Visualize top feature-specific R^2 ----
vis.rsq(
    phi_rsq,
    label=feature_names,
    rotation=30,
    save_name="boston_housing",
    color_map_name="Pastel2"
)

# Show 20 informative observations, selected from both extremes of row totals
vis.heatmap(
    local_result,
    feature_names=feature_names,
    n_show=20,
    save_name="boston_housing_heatmap",
)
```

<p align="center">
  <img width="500" alt="Feature-specific R² for the Boston housing XGBoost model" src="https://raw.githubusercontent.com/catstats/Q-SHAP/master/figs/boston_housing.png" />
</p>

</details>

<details>
<summary>Use the Boston housing data with LightGBM or CatBoost</summary>

The same `gazer(model).rsq(x, y)` call works for LightGBM:

```python
import lightgbm as lgb
from qshap import gazer

model = lgb.LGBMRegressor(
    max_depth=2,
    n_estimators=50,
    learning_rate=0.1,
    verbose=-1,
    random_state=42,
).fit(x, y)

phi_rsq = gazer(model).rsq(x, y)
```

And for CatBoost:

```python
import catboost as cb
from qshap import gazer

model = cb.CatBoostRegressor(
    depth=2,
    iterations=50,
    learning_rate=0.1,
    loss_function="RMSE",
    verbose=False,
    allow_writing_files=False,
    random_seed=42,
).fit(x, y)

phi_rsq = gazer(model).rsq(x, y)
```

Numeric CatBoost regressors support all three grow policies. `SymmetricTree`
uses the specialized cached global backend; `Depthwise` and `Lossguide`
automatically use the general-tree backend. CatBoost float32 split boundaries
and `nan_mode` routing are preserved. Models containing categorical
(`OnlineCtr`) splits are rejected explicitly because those splits cannot be
represented as raw input-column thresholds.

</details>

## Documentation and source builds

The [full public API](https://github.com/catstats/Q-SHAP/blob/master/docs/api.rst), [installation guide](https://github.com/catstats/Q-SHAP/blob/master/docs/installation.rst),
[quick start](https://github.com/catstats/Q-SHAP/blob/master/docs/quickstart.rst),
and [worked examples](https://github.com/catstats/Q-SHAP/blob/master/docs/examples/index.rst) are provided as Sphinx sources. Build
them with `python -m pip install ".[docs]"` followed by
`python -m sphinx -W --keep-going -b html docs docs/_build/html`.

Source builds require a C++17 compiler and matching Python development
headers. On Ubuntu 26.04, `python3-dev` targets the distribution's default
Python, so it cannot fix a separately installed Python 3.12's missing
`Python.h`. Follow the interpreter-specific instructions in the installation
guide.

For parallel scripts, put execution under `if __name__ == "__main__":`.
The progress bar counts completed chunks and is displayed before workers
start. Startup/import/compilation can delay the first completed chunk;
small workloads may run faster with the default `ncore=1`.

<details>
<summary>Model-specific imports</summary>

Use the import that matches the model backend you fit:

```python
import numpy as np
from qshap import gazer, vis

# Pick one or more model libraries:
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
```

</details>

## Citation

**Software paper**

```bibtex
@misc{jiang2026qshap,
  author        = {Jiang, Zhongli and Zhang, Min and Zhang, Dabao},
  title         = {{qshap}: Fast Shapley Decomposition of {$R^2$} for Gradient-Boosted Trees},
  year          = {2026},
  eprint        = {2608.24104},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ML},
  doi           = {10.48550/arXiv.2608.24104},
  url           = {https://arxiv.org/abs/2608.24104v2}
}
```

**Method paper**

```bibtex
@inproceedings{10.5555/3762387.3762469,
author = {Jiang, Zhongli and Zhang, Min and Zhang, Dabao},
title = {Fast calculation of feature contributions in boosting trees},
year = {2025},
publisher = {JMLR.org},
numpages = {17},
location = {Rio de Janeiro, Brazil},
series = {UAI '25}
}

```

## Reference

- Jiang, Z., Zhang, M., & Zhang, D. (2026). qshap: Fast Shapley Decomposition of R² for Gradient-Boosted Trees. [arXiv:2608.24104v2](https://arxiv.org/abs/2608.24104v2).
- Jiang, Z., Zhang, M., & Zhang, D. (2025). Fast calculation of feature contributions in boosting trees. *Proceedings of the 41st Conference on Uncertainty in Artificial Intelligence (UAI)*, 82:1859 - 1875

## Container Images

We provide pre-built images, available for both Docker and Singularity, with all necessary packages for Q-SHAP in Python 3.12:

- **Docker:**  
  You can pull the Docker image using the following command:
  ```sh
  docker pull catstat/xai
  ```
- **Singularity:**  
  You can pull the Docker image using the following command:
  ```sh
  singularity pull docker://catstat/xai:0.1
  ```
