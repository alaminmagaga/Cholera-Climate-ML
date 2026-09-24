from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class SigmoidCalibrator:
    """Small serializable probability calibrator with a stable import path."""

    def __init__(self):
        self.model = LogisticRegression(C=1.0, solver="lbfgs")

    @staticmethod
    def _logit(probability):
        clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def fit(self, probability, target):
        self.model.fit(self._logit(probability), np.asarray(target, dtype=int))
        return self

    def predict(self, probability):
        return self.model.predict_proba(self._logit(probability))[:, 1]
