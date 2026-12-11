"""Named results of a Q-SHAP R-squared decomposition."""

import numpy as np
import pandas as pd
from numpy.lib.mixins import NDArrayOperatorsMixin


class qshap_result(NDArrayOperatorsMixin):
    """A named feature decomposition returned by :meth:`qshap.gazer.rsq`.

    Attributes
    ----------
    rsq : numpy.ndarray
        Feature contributions in the evaluation columns' original order.
    feature_names : tuple of str
        Labels in the same order as ``rsq``.
    loss, local_rsq : numpy.ndarray or None
        Raw squared-loss contributions and normalized contributions to global
        R-squared. Both are None when local output was not requested.
    total_rsq : float
        The sum of the feature contributions.

    NumPy operations use the global vector. Use ``rsq`` or ``np.asarray(result)``
    when an actual NumPy array is needed.
    """

    def __init__(self, rsq, feature_names, *, loss=None, local_rsq=None):
        self.rsq = np.asarray(rsq)
        self.feature_names = tuple(feature_names)
        self.loss = loss
        self.local_rsq = local_rsq

    @property
    def total_rsq(self):
        return float(self.rsq.sum())

    @property
    def shape(self):
        """Shape of the global contribution vector."""
        return self.rsq.shape

    def __getitem__(self, index):
        return self.rsq[index]

    def __len__(self):
        return len(self.rsq)

    def __array__(self, dtype=None, copy=None):
        if copy is True:
            return np.array(self.rsq, dtype=dtype, copy=True)
        if copy is False and dtype is not None and np.dtype(dtype) != self.rsq.dtype:
            raise ValueError("A dtype change requires copying the R-squared vector")
        return np.asarray(self.rsq, dtype=dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        arrays = tuple(value.rsq if isinstance(value, qshap_result) else value
                       for value in inputs)
        if kwargs.get("out") is not None:
            kwargs["out"] = tuple(value.rsq if isinstance(value, qshap_result) else value
                                  for value in kwargs["out"])
        return getattr(ufunc, method)(*arrays, **kwargs)

    def __repr__(self):
        return (f"qshap_result(total_rsq={self.total_rsq:.6f}, "
                f"n_features={len(self)}, local={self.local_rsq is not None})")

    def sum(self, *args, **kwargs):
        """Sum the global contribution vector using NumPy's sum arguments."""
        return self.rsq.sum(*args, **kwargs)

    def summary(self):
        """Return a data frame of named contributions ranked from largest to smallest."""
        order = np.argsort(-self.rsq, kind="stable")
        return pd.DataFrame({
            "feature": np.asarray(self.feature_names)[order],
            "r_squared": self.rsq[order],
        })

    def plot(self, kind="rsq", **kwargs):
        """Plot global bars or a local heatmap using the stored feature labels.

        Use ``kind="rsq"`` for global contributions and ``kind="heatmap"`` for
        a result computed with ``local=True``. Additional keyword arguments
        are passed to the selected visualization method.
        """
        from qshap.vis_module import vis

        if kind == "rsq":
            kwargs.setdefault("label", self.feature_names)
            return vis.rsq(self.rsq, **kwargs)
        if kind == "heatmap":
            if self.local_rsq is None:
                raise ValueError("The heatmap requires rsq(..., local=True)")
            kwargs.setdefault("feature_names", self.feature_names)
            return vis.heatmap(self, **kwargs)
        raise ValueError("kind must be 'rsq' or 'heatmap'")
