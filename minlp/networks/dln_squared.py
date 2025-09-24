# networks/dln_squared.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class SquaredDLN:
    """
    Depth-2 'squared' diagonal linear network:
        beta = w_plus^2 - w_minus^2    (elementwise)
        yhat = X @ beta

    Theorem 1 setting: initialize with w_plus(0) = w_minus(0) = alpha * 1_d.
    """
    w_plus: np.ndarray   # shape (d,)
    w_minus: np.ndarray  # shape (d,)

    @classmethod
    def init_ones(cls, d: int, alpha: float) -> "SquaredDLN":
        if alpha < 0:
            raise ValueError("alpha must be nonnegative.")
        one = np.ones(d, dtype=float)
        return cls(w_plus=alpha * one.copy(), w_minus=alpha * one.copy())

    def beta(self) -> np.ndarray:
        # Effective linear predictor beta = w_+^2 - w_-^2
        return self.w_plus**2 - self.w_minus**2

    def forward(self, X: np.ndarray) -> np.ndarray:
        return X @ self.beta()

    def parameters_l2_sq(self) -> float:
        # Useful diagnostic: ||w_+||^2 + ||w_-||^2
        return float(np.dot(self.w_plus, self.w_plus) + np.dot(self.w_minus, self.w_minus))

