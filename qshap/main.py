import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from numbers import Integral, Real

import numpy as np
import shap
import sklearn.ensemble
import sklearn.tree
from tqdm.auto import tqdm

from qshap.boosting_importance import _response_mean_sst, fast_catboost_qshap_r2
from qshap.catboost_backend import catboost_float_features, route_tree_leaf_nodes
from qshap.qshap import loss_from_tree_contributions, loss_treeshap
from qshap.result import qshap_result
from qshap.utils import (
    catboost_formatter,
    divide_chunks,
    lgb_formatter,
    simple_trees_to_shap_models,
    store_complex_root,
    store_complex_v_invc,
    summarize_tree,
    summarize_xgb_round,
    xgb_formatter,
)

try:
    import xgboost
except ImportError:  # pragma: no cover - depends on optional extras
    xgboost = None

try:
    import lightgbm
except ImportError:  # pragma: no cover - depends on optional extras
    lightgbm = None

try:
    import catboost
except ImportError:  # pragma: no cover - depends on optional extras
    catboost = None


def _is_xgboost_regressor(model):
    return xgboost is not None and isinstance(model, xgboost.sklearn.XGBRegressor)


def _is_lightgbm_regressor(model):
    return lightgbm is not None and isinstance(model, lightgbm.sklearn.LGBMRegressor)


def _is_catboost_regressor(model):
    return catboost is not None and isinstance(model, catboost.CatBoostRegressor)


def _supported_models_message():
    return (
        "Supported models are: scikit-learn DecisionTreeRegressor, "
        "scikit-learn GradientBoostingRegressor, XGBoost XGBRegressor "
        "(install with `pip install qshap[xgboost]`), LightGBM LGBMRegressor "
        "(install with `pip install qshap[lightgbm]`), and CatBoostRegressor "
        "(install with `pip install qshap[catboost]`)."
    )


def _resolve_ncore(ncore, n_samples):
    """Validate a worker request and cap it to useful available workers."""
    if isinstance(ncore, bool) or not isinstance(ncore, Integral):
        raise TypeError("ncore must be an integer or -1 to use all available cores")
    if n_samples < 1:
        raise ValueError("x must contain at least one sample")

    available_cores = os.cpu_count() or 1
    if ncore == -1:
        requested_cores = available_cores
    elif ncore < 1:
        raise ValueError("ncore must be a positive integer or -1")
    else:
        requested_cores = int(ncore)

    return min(requested_cores, available_cores, n_samples)


def _save_model_json(model, *, package_name):
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    model_filename = tmp.name
    tmp.close()
    try:
        if package_name == "catboost":
            model.save_model(model_filename, format="json")
        else:
            model.save_model(model_filename)

        with open(model_filename, "r") as file:
            return json.load(file)
    finally:
        if os.path.exists(model_filename):
            os.remove(model_filename)


def _catboost_training_feature_names(model, model_data):
    names = tuple(model.feature_names_ or ())
    features = model_data.get("features_info", {}).get("float_features", ())
    explicit_names = {
        feature.get("flat_feature_index"): feature.get("feature_id")
        for feature in features
    }
    # CatBoost fills unnamed columns with strings such as "0" in feature_names_.
    if (names and len(features) == len(names) == len(set(names))
            and all(name and explicit_names.get(index) == name
                    for index, name in enumerate(names))):
        return names
    return None


class gazer:
    """Prepare a fitted regression tree model for Q-SHAP.

    Parameters
    ----------
    model : fitted regressor
        A scikit-learn DecisionTreeRegressor or GradientBoostingRegressor,
        XGBoost XGBRegressor, LightGBM LGBMRegressor, or CatBoostRegressor.
        Optional model libraries must be installed separately or through extras.
        Raw XGBoost Booster and classifier objects are not supported by this API.

    Raises
    ------
    NotImplementedError
        If the fitted model or a model's split representation is unsupported.
    ValueError
        If model parsing encounters invalid or unsupported metadata.

    Notes
    -----
    The explainer caches parsed trees and numerical preparation for reuse.
    XGBoost and LightGBM trees must use numeric threshold splits.
    CatBoost accepts numeric scalar regression trees using SymmetricTree,
    Depthwise, or Lossguide. Categorical/CTR, text, and embedding split
    representations are not supported. Input columns must retain training order.
    """
    def __init__(self, model):
        self.model = model
        self.explainer = None
        self.model_kind = None

        if isinstance(model, sklearn.tree.DecisionTreeRegressor):
            self.model_kind = "sklearn_tree"
            self.explainer = shap.TreeExplainer(model)
            self.max_depth = model.tree_.max_depth

        elif isinstance(model, sklearn.ensemble.GradientBoostingRegressor):
            self.model_kind = "sklearn_gbdt"
            if model.init_ != "zero":
                self.explainer = shap.TreeExplainer(model)
            self.max_depth = model.max_depth

        elif _is_xgboost_regressor(model):
            self.model_kind = "xgboost"
            max_depth_xgb = model.get_params().get("max_depth")
            self.max_depth = max_depth_xgb if max_depth_xgb is not None and max_depth_xgb > 0 else 6

            model_data = _save_model_json(model, package_name="xgboost")
            self.xgb_round_ptr = self._xgb_round_boundaries(model_data)
            base_score = model_data["learner"]["learner_model_param"]["base_score"]
            if isinstance(base_score, str):
                base_score = base_score.replace("[", "").replace("]", "")
            elif isinstance(base_score, list):
                base_score = base_score[0]
            self.base_score = np.float64(base_score)
            self.xgb_res = xgb_formatter(model_data, self.max_depth)

        elif _is_lightgbm_regressor(model):
            self.model_kind = "lightgbm"
            max_depth_lgb = model.get_params().get("max_depth")
            self.max_depth = max_depth_lgb if max_depth_lgb is not None and max_depth_lgb > 0 else 31
            self.lgb_res = self._parse_lightgbm_trees()

        elif _is_catboost_regressor(model):
            self.model_kind = "catboost"
            model_data = _save_model_json(model, package_name="catboost")
            self.catboost_is_symmetric = "oblivious_trees" in model_data
            self._catboost_training_names = _catboost_training_feature_names(model, model_data)
            self.catboost_res, self.base_score, self.max_depth = catboost_formatter(model_data)
            self.catboost_shap_res = simple_trees_to_shap_models(self.catboost_res)

        else:
            raise NotImplementedError(f"Model not supported yet. {_supported_models_message()}")

        if self.model_kind in ("xgboost", "lightgbm"):
            self._numeric_splits_checked = True

        # store v_inc * c /d evaluated at complex roots
        self.store_v_invc = store_complex_v_invc(self.max_depth * 2)
        self.store_z = store_complex_root(self.max_depth * 2)
        
    def _xgb_round_boundaries(self, model_data):
        learner = model_data["learner"]
        params = learner["learner_model_param"]
        if int(params.get("num_target", 1)) > 1 or int(params.get("num_class", 0)) > 1:
            raise ValueError("Q-SHAP requires a single-output XGBoost regressor")
        model = learner["gradient_booster"]["model"]
        count = len(model["trees"])
        rounds = self.model.get_booster().num_boosted_rounds()
        ptr = model.get("iteration_indptr")
        if ptr is None and rounds > 0 and count > 0 and count % rounds == 0:
            ptr = range(0, count + 1, count // rounds)
        if (ptr is None or len(ptr) != rounds + 1 or ptr[0] != 0 or ptr[-1] != count
                or any(a >= b for a, b in zip(ptr, ptr[1:]))):
            raise ValueError("Invalid XGBoost tree boundaries for boosting rounds")
        return tuple(ptr)

    def _parse_lightgbm_trees(self):
        booster = self.model.booster_
        return lgb_formatter(booster.trees_to_dataframe(), self.max_depth,
                             feature_names=booster.feature_name())

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Old caches lost the distinction between category sets and thresholds.
        if (state.get("model_kind") in ("xgboost", "lightgbm")
                and not state.get("_numeric_splits_checked")):
            self.__init__(self.model)
            return
        # Older pickles cached LightGBM trees without the fitted missing policies.
        if (getattr(self, "model_kind", None) == "lightgbm"
                and getattr(self.lgb_res[0], "lgb_missing_type", None) is None):
            self.lgb_res = self._parse_lightgbm_trees()
        elif getattr(self, "model_kind", None) == "xgboost" and not hasattr(self, "xgb_round_ptr"):
            self.xgb_round_ptr = self._xgb_round_boundaries(
                _save_model_json(self.model, package_name="xgboost")
            )
        elif state.get("model_kind") == "catboost" and "_catboost_training_names" not in state:
            model_data = _save_model_json(self.model, package_name="catboost")
            self._catboost_training_names = _catboost_training_feature_names(self.model, model_data)

    def _prepare_data(self, x, y):
        columns = getattr(x, "columns", None)
        try:
            x = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("x must be a two-dimensional numeric feature matrix") from exc
        if x.ndim != 2 or 0 in x.shape or np.isinf(x).any():
            raise ValueError("x must be a nonempty two-dimensional numeric matrix without infinities")

        try:
            y = np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must be a numeric vector with one value per row of x") from exc
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.shape != (len(x),):
            raise ValueError("y must have one value per row of x")

        model = getattr(self, "model", None)
        n_features = getattr(model, "n_features_in_", None)
        # A loaded CatBoost model may report zero when this metadata is absent.
        if n_features and x.shape[1] != n_features:
            raise ValueError(f"x has {x.shape[1]} columns, but the fitted model requires {n_features}")

        training_names = getattr(model, "feature_names_in_", None)
        if self.model_kind == "xgboost":
            training_names = model.get_booster().feature_names
        elif self.model_kind == "catboost" and columns is not None:
            training_names = self._catboost_training_names
        if columns is not None:
            names = tuple(map(str, columns))
            if training_names is not None and names != tuple(map(str, training_names)):
                raise ValueError("feature_names mismatch: x columns must match the fitted model's training order")
        elif training_names is not None:
            names = tuple(map(str, training_names))
        elif self.model_kind == "catboost" and len(model.feature_names_ or ()) == x.shape[1]:
            names = tuple(model.feature_names_)
        elif self.model_kind == "lightgbm":
            names = tuple(model.feature_name_)
        else:
            names = tuple(f"Feature_{index + 1}" for index in range(x.shape[1]))
        return x, y, names

    def get_tree(self, tree=0):
        """Return the parsed fields of one tree.

        Parameters
        ----------
        tree : int, optional
            Zero-based tree index (default 0). Python indexing also accepts negative
            indices; R's ``get_tree`` instead uses one-based positive indices.

        Returns
        -------
        dict
            ``children_left``, ``children_right`` (zero-based children, -1 at leaves),
            ``feature`` (zero-based columns, -1 at leaves), ``threshold``,
            ``max_depth``, ``n_node_samples`` (node cover/weight), ``value``,
            ``node_count``, ``default_left`` (missing routing, possibly None),
            and ``xgboost_split`` (strict float32 split convention). For LightGBM
            trees, ``lgb_missing_type`` gives each split's native missing policy
            (0 for None, 1 for Zero, 2 for NaN).

        Raises
        ------
        IndexError
            If the tree index is out of range.
        TypeError
            If the tree index cannot be used for sequence indexing.
        """
        if isinstance(tree, bool) or not isinstance(tree, Integral):
            raise TypeError("tree must be an integer index")
        if self.model_kind == "sklearn_tree":
            trees = [self.model.tree_]
        elif self.model_kind == "sklearn_gbdt":
            trees = [estimator.tree_ for estimator in self.model.estimators_.ravel()]
        elif self.model_kind == "xgboost":
            trees = self.xgb_res
        elif self.model_kind == "lightgbm":
            trees = self.lgb_res
        else:
            trees = self.catboost_res
        if not -len(trees) <= tree < len(trees):
            raise IndexError(f"tree index {tree} is out of range for {len(trees)} trees")
        parsed_tree = trees[tree]
        fields = (
            "children_left", "children_right", "feature", "threshold",
            "max_depth", "n_node_samples", "value", "node_count",
            "default_left", "xgboost_split",
        )
        result = {name: getattr(parsed_tree, name) for name in fields[:8]}
        result["default_left"] = getattr(parsed_tree, "default_left", None)
        result["xgboost_split"] = getattr(parsed_tree, "xgboost_split", False)
        if self.model_kind == "lightgbm":
            result["lgb_missing_type"] = parsed_tree.lgb_missing_type
        return result


    def loss(self, x, y, y_mean_ori=None, progress_bar=True, backend="auto"):
        """Compute observation-level contributions to the change in squared loss.

        Parameters
        ----------
        x : numpy.ndarray of shape (n_samples, n_features)
            Numeric feature matrix in the fitted model's column order.
        y : numpy.ndarray of shape (n_samples,)
            Numeric responses corresponding to the rows of ``x``.
        y_mean_ori : float or None, optional
            Optional override for scikit-learn gradient boosting's first-stage
            baseline. By default the fitted initializer supplies that prediction.
        progress_bar : bool, optional
            Display progress over trees where supported. Defaults to True.
        backend : {"auto", "cpp", "numba"}, optional
            General-tree quadratic-term implementation. ``auto`` uses the compiled
            extension when available and warns before falling back to Numba.
            ``cpp`` requires the extension; ``numba`` uses the reference backend.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            Raw loss contributions. Negating and dividing by the full-sample
            ``sum((y - mean(y)) ** 2)`` gives contributions to global R-squared.
            These are not per-observation R-squared values.

        Raises
        ------
        ValueError
            If a backend name or supported backend input is invalid.
        RuntimeError
            If ``backend="cpp"`` is requested but the extension cannot load.
        """
        x, y, _ = self._prepare_data(x, y)
        if not np.isfinite(y).all():
            raise ValueError("loss requires finite response values")
        if not isinstance(progress_bar, (bool, np.bool_)):
            raise TypeError("progress_bar must be a boolean")
        if backend not in ("auto", "cpp", "numba"):
            raise ValueError("backend must be one of 'auto', 'cpp', or 'numba'")
        if y_mean_ori is not None and (not isinstance(y_mean_ori, Real) or not np.isfinite(y_mean_ori)):
            raise ValueError("y_mean_ori must be a finite numeric scalar")
        model = self.model
        store_v_invc = self.store_v_invc 
        store_z = self.store_z
        explainer = self.explainer

        if self.model_kind == "sklearn_tree":
            summary_tree = summarize_tree(model.tree_)
            loss = loss_treeshap(x, y, summary_tree, store_v_invc, store_z, explainer, backend=backend)

        # GBM 
        elif self.model_kind == "sklearn_gbdt":
            previous_prediction = y_mean_ori
            if previous_prediction is None:
                previous_prediction = 0.0 if model.init_ == "zero" else model.init_.predict(x)
            loss = np.zeros_like(x, dtype=np.float64)
            stages = zip(model.estimators_[:, 0], model.staged_predict(x))
            if progress_bar:
                stages = tqdm(stages, total=len(model))
            for estimator, prediction in stages:
                summary_tree = summarize_tree(estimator.tree_)
                loss += loss_treeshap(
                    x, y - previous_prediction, summary_tree, store_v_invc, store_z,
                    shap.TreeExplainer(estimator), model.learning_rate, backend=backend,
                )
                previous_prediction = prediction

        # XGBOOST 
        elif self.model_kind == "xgboost":

            booster = model.get_booster()
            dmatrix = xgboost.DMatrix(x)
            if dmatrix.feature_names is None and booster.feature_names is not None:
                dmatrix.feature_names = booster.feature_names
            loss = np.zeros_like(x, dtype=np.float64)
            cumulative_prediction = np.full(x.shape[0], self.base_score, dtype=np.float64)
            rounds = range(len(self.xgb_round_ptr) - 1)
            for i in tqdm(rounds) if progress_bar else rounds:
                start, end = self.xgb_round_ptr[i:i + 2]
                summary = summarize_xgb_round(self.xgb_res[start:end])
                round_model = booster[i]
                shap_values = round_model.predict(dmatrix, pred_contribs=True)
                loss += loss_from_tree_contributions(
                    x, y - cumulative_prediction, summary, store_v_invc, store_z,
                    shap_values[:, :-1], backend=backend,
                )
                cumulative_prediction += round_model.predict(dmatrix, output_margin=True) - self.base_score

        # LightGBM
        elif self.model_kind == "lightgbm":
            lgb_res = self.lgb_res
            booster = model.booster_
            num_tree = len(lgb_res)

            loss = np.zeros_like(x, dtype=np.float64)
            cumulative_prediction = np.zeros(x.shape[0], dtype=np.float64)

            iterator = tqdm(range(num_tree)) if progress_bar else range(num_tree)

            for i in iterator:
                res = y - cumulative_prediction
                summary_tree = summarize_tree(lgb_res[i])
                # The native first-order terms honor each split's missing policy.
                # Their sum, including the bias column, is this tree's raw score.
                contributions = booster.predict(
                    x, start_iteration=i, num_iteration=1, pred_contrib=True
                )
                loss += loss_from_tree_contributions(
                    x, res, summary_tree, store_v_invc, store_z, contributions[:, :-1],
                    backend=backend,
                )
                cumulative_prediction += contributions.sum(axis=1)

        # CatBoost
        elif self.model_kind == "catboost":
            x = catboost_float_features(x)
            cb_res = self.catboost_res
            cb_shap_res = self.catboost_shap_res
            num_tree = len(cb_res)

            loss = np.zeros_like(x, dtype=np.float64)
            cumulative_prediction = np.full(
                x.shape[0], self.base_score, dtype=np.float64
            )

            iterator = tqdm(range(num_tree)) if progress_bar else range(num_tree)

            for i in iterator:
                res = y - cumulative_prediction

                summary_tree = summarize_tree(cb_res[i])
                explainer = shap.TreeExplainer(cb_shap_res[i])
                loss += loss_treeshap(x, res, summary_tree, store_v_invc, store_z, explainer, 1, backend=backend)
                leaf_nodes = route_tree_leaf_nodes(x, cb_res[i])
                cumulative_prediction += cb_res[i].value[leaf_nodes]

        return loss
    

    def rsq(self, x, y, loss_out=False, ncore=1, nsample=None, nfrac=None,
            random_state=42, progress_bar=True, backend="auto", local=None):
        """Decompose the fitted model's R-squared into feature contributions.

        Parameters
        ----------
        x : numpy.ndarray or pandas.DataFrame of shape (n_samples, n_features)
            Numeric features in training order. Data frame column names
            label the result. For an array, model names are used when available.
        y : numpy.ndarray or pandas.Series of shape (n_samples,)
            Numeric responses corresponding by position to the rows of ``x``.
        loss_out : bool, optional
            Legacy spelling for requesting local output. Defaults to False.
        ncore : int, optional
            Worker processes, default 1; -1 requests available CPUs. Capped by CPU
            count and sample size. Start scripts under a ``__main__`` guard.
        nsample : int or None, optional
            Evaluate a random subset of at least two rows and fewer than the
            original row count. Takes precedence over ``nfrac``.
        nfrac : float or None, optional
            Subsample fraction strictly between 0 and 1; must select at least two rows.
        random_state : int, optional
            NumPy random seed for subsampling, default 42.
        progress_bar : bool, optional
            Display tree progress for serial execution or completed chunks for
            parallel execution. Defaults to True. Worker startup precedes completion.
        backend : {"auto", "cpp", "numba"}, optional
            General-tree quadratic-term implementation. ``auto`` uses the compiled
            extension when available and warns before falling back to Numba.
            ``cpp`` requires the extension; ``numba`` uses the reference backend.
        local : bool or None, optional
            Alias overriding ``loss_out`` when supplied. ``True`` includes both
            local matrices in the result; defaults to None.

        Returns
        -------
        qshap_result
            Named global feature contributions with printing, summary, and
            plotting methods. With local output, ``loss`` contains the raw
            loss contributions and ``local_rsq = -loss / SST``; column sums
            equal ``rsq``. Rows follow the input or sampled row order.

        Raises
        ------
        ValueError
            If the response is misaligned, has zero variance or contains non-finite
            evaluated values, a sampling size/fraction is invalid, fewer than two
            rows are evaluated, or ``ncore`` is not positive or -1.
        TypeError
            If ``ncore`` or ``nsample`` is not an integer (booleans are rejected).
        RuntimeError
            If a required compiled backend cannot load.

        Notes
        -----
        Numeric symmetric CatBoost models use the specialized cached global
        algorithm when local output is disabled. This path is independent of
        ``backend`` and ``ncore``. Local output uses the matrix-valued path.
        Global feature contributions can be negative. The loss decomposition
        uses the trees' expectation baselines, so its sum need not exactly equal
        ``model.score(x, y)`` when those baselines differ from the response mean.
        Parallel processes can cost more than serial computation for small datasets.
        """

        loss_out = loss_out if local is None else local
        if not isinstance(loss_out, (bool, np.bool_)):
            raise TypeError("local and loss_out must be boolean when supplied")
        if not isinstance(progress_bar, (bool, np.bool_)):
            raise TypeError("progress_bar must be a boolean")
        if backend not in ("auto", "cpp", "numba"):
            raise ValueError("backend must be one of 'auto', 'cpp', or 'numba'")
        x, y, feature_names = self._prepare_data(x, y)

        if nsample is not None:
            if isinstance(nsample, bool) or not isinstance(nsample, Integral):
                raise TypeError("nsample must be an integer")
            if not 2 <= nsample < len(x):
                raise ValueError("nsample must select at least two rows and fewer than all rows")
        elif nfrac is not None:
            if not isinstance(nfrac, Real) or not 0 < nfrac < 1:
                raise ValueError("nfrac must be strictly between 0 and 1")
            nsample = int(len(x) * nfrac)
            if nsample < 2:
                raise ValueError("nfrac must select at least two rows")

        if nsample is not None:
            sample_ind = np.random.RandomState(random_state).choice(len(x), nsample, replace=False)
            x = x[sample_ind]
            y = y[sample_ind]

        ncore = _resolve_ncore(ncore, len(x))

        if (
            self.model_kind == "catboost"
            and self.catboost_is_symmetric
            and not loss_out
        ):
            rsq = fast_catboost_qshap_r2(self, x, y, compute_sd=False)
            return qshap_result(rsq, feature_names)

        _, sst = _response_mean_sst(y)
        if ncore==1:
            loss = self.loss(x, y, progress_bar=progress_bar, backend=backend)
        else:
            x_chunks = divide_chunks(x, ncore)
            y_chunks = divide_chunks(y, ncore)

            # Display progress before starting workers. Collect in completion
            # order, but concatenate in input order so local rows stay aligned.
            results = [None] * ncore
            with tqdm(total=ncore, desc="Q-SHAP chunks", unit="chunk",
                      disable=not progress_bar) as progress:
                with ProcessPoolExecutor(max_workers=ncore) as executor:
                    futures = {
                        executor.submit(self.loss, x_chunks[i], y_chunks[i],
                                        progress_bar=False, backend=backend): i
                        for i in range(ncore)
                    }
                    for future in as_completed(futures):
                        results[futures[future]] = future.result()
                        progress.update(1)
            
            loss = np.concatenate(results) 

        local_rsq = -loss / sst
        rsq = np.sum(local_rsq, axis=0)

        if loss_out:
            return qshap_result(rsq, feature_names, loss=loss, local_rsq=local_rsq)
        return qshap_result(rsq, feature_names)
        

    @staticmethod
    def gcorr(rsq_res):
        """Take the square root of feature R-squared contributions.

        Parameters
        ----------
        rsq_res : qshap_result or numpy.ndarray of shape (n_features,)
            Result object or global contribution vector.

        Returns
        -------
        numpy.ndarray
            Elementwise square roots. Negative contributions produce NaN with the
            NumPy invalid-value warning; they are not clipped.
        """
        return np.sqrt(rsq_res)
