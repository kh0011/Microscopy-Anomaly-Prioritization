"""Label-free scoring and ranking of all candidates in one image (Section 2.5)."""

from numbers import Integral

import numpy as np

FEATURES = ["image_id", "x", "y", "E", "V", "mean_log_variance", "mean_elementwise_ratio"]


def _standardize(values):
    if np.ptp(values) == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / values.std(ddof=0)


class ImageScores:
    """Use one complete image, with only the columns in FEATURES, in any row order."""

    def __init__(self, image):
        if sorted(image.columns) != sorted(FEATURES):
            raise ValueError("Pass only the columns in FEATURES")
        if image.isna().any().any() or image.image_id.nunique() != 1:
            raise ValueError("Supply one nonempty image without missing values")
        self.x, self.y = image[["x", "y"]].to_numpy(dtype=np.float64, copy=True).T
        if not np.isfinite([self.x, self.y]).all() or image.duplicated(["x", "y"]).any():
            raise ValueError("Expected finite, distinct coordinate pairs")
        values = image[FEATURES[3:]].to_numpy(dtype=np.float64, copy=True)
        error, variance, self.log_variance, self.ratio = values.T
        if not np.isfinite(values).all() or (variance <= 0).any():
            raise ValueError("Readouts must be finite with strictly positive variance")
        if (error < 0).any() or (self.ratio < 0).any():
            raise ValueError("Squared error and its elementwise ratio must be nonnegative")
        self.terms = {"E": error, "V": variance, "N": error / variance}
        self.standardized = {key: _standardize(term) for key, term in self.terms.items()}

    def single(self, name, *, sign, alpha=None):
        """Direct E, V, N, NLL or WNLL as a whole. Only WNLL takes alpha."""
        if sign not in (-1, 1):
            raise ValueError("Use sign +1 or -1")
        if name == "WNLL":
            if alpha is None or not 0 <= alpha <= 1:
                raise ValueError("WNLL requires alpha in [0, 1]")
            return sign * (alpha * self.ratio + (1 - alpha) * self.log_variance)
        if alpha is not None:
            raise ValueError("Only WNLL takes alpha")
        if name == "NLL":
            return sign * (self.ratio + self.log_variance) / 2
        if name not in self.terms:
            raise ValueError("Choose E, V, N, NLL or WNLL")
        return sign * self.terms[name]

    def composite(self, name, *, weight, signs):
        """Combine two within-image z-scores. Weight applies to the first term."""
        if name not in ("EV", "EN", "VN") or not 0 <= weight <= 1:
            raise ValueError("Choose EV, EN or VN and a weight in [0, 1]")
        first, second = signs
        if first not in (-1, 1) or second not in (-1, 1):
            raise ValueError("Specify two signs, each +1 or -1")
        left, right = (self.standardized[key] for key in name)
        return weight * first * left + (1 - weight) * second * right

    def order(self, scores):
        """Return row positions by descending score, then ascending y and x."""
        values = np.asarray(scores, dtype=np.float64)
        if values.shape != self.x.shape or not np.isfinite(values).all():
            raise ValueError("Supply one finite directed score per candidate in input order")
        return np.lexsort((self.x, self.y, -values))

    def review(self, scores, *, percent):
        """Return positions for .iloc using a floored per-image percentage budget."""
        if not isinstance(percent, Integral) or not 0 <= percent <= 100:
            raise ValueError("Specify an integer percentage from 0 to 100")
        quota = len(self.x) * int(percent) // 100
        return self.order(scores)[:quota]
