"""Strict 1 km spatial-block 5-fold CV multi-modal wildfire fusion & ablation engine.

Evaluates 6 controlled arms on identical held-out CAL FIRE DINS structures (`label_destroyed`
in `{0, 1}`) with ZERO spatial leakage:
  - PCA on 1024-dim NAIP & Sentinel-2 Clay v1.5 embedding diffs is fit STRICTLY inside
    each CV training fold (never on validation folds).
  - Scalers, models, probability calibration (Platt sigmoid), decision thresholds, and
    split-conformal thresholds are fit STRICTLY inside each CV training fold.
  - 1,000-iteration paired spatial-block bootstrap (resampling 1 km UTM blocks, respecting
    spatial autocorrelation) produces 95% CIs and two-sided p-values vs. Arm 1 (dNBR).

Uses scikit-learn (`HistGradientBoostingClassifier` + `LogisticRegression`) when installed,
and includes a deterministic pure-NumPy GBDT + L2-Logistic fallback so offline unit tests
run identically with zero extra dependencies while reporting the exact backend honestly.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Spatial-block fold assignment & leakage guard
# ---------------------------------------------------------------------------


def compute_spatial_block_ids(
    xs_utm: np.ndarray,
    ys_utm: np.ndarray,
    *,
    block_size_m: float = 1000.0,
) -> np.ndarray:
    """Assign deterministic 1 km x 1 km UTM grid block IDs (`BX_BY`)."""
    bx = np.floor(np.asarray(xs_utm, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    by = np.floor(np.asarray(ys_utm, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    return np.array([f"{x}_{y}" for x, y in zip(bx, by)], dtype=object)


def assign_stratified_spatial_folds(
    block_ids: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign deterministic stratified spatial-block CV folds (0..n_splits-1).

    Every structure sharing the same `block_id` is guaranteed to land in the exact
    same fold. Blocks are sorted by positive count and greedily balanced across folds
    (with deterministic tie-breaking from `seed`) so class prevalence is well-balanced.
    """
    b_arr = np.asarray(block_ids, dtype=object)
    y_arr = np.asarray(labels, dtype=np.int64)
    unique_blocks = sorted(set(b_arr.tolist()))
    if len(unique_blocks) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct spatial blocks for {n_splits}-fold CV; "
            f"got {len(unique_blocks)}."
        )

    rng = np.random.default_rng(seed)
    tie_breaker = {b: float(rng.random()) for b in unique_blocks}

    block_stats: list[tuple[int, int, float, str]] = []
    for b in unique_blocks:
        m = b_arr == b
        labeled = m & np.isin(y_arr, (0, 1))
        n_pos = int(np.sum(y_arr[labeled] == 1))
        n_tot = int(np.sum(labeled))
        block_stats.append((n_pos, n_tot, tie_breaker[b], str(b)))

    # Sort descending by positive count, then total count, then deterministic RNG tie-breaker
    block_stats.sort(key=lambda item: (-item[0], -item[1], item[2]))

    fold_pos = np.zeros(n_splits, dtype=np.int64)
    fold_neg = np.zeros(n_splits, dtype=np.int64)
    fold_tot = np.zeros(n_splits, dtype=np.int64)
    block_to_fold: dict[str, int] = {}

    for n_pos, n_tot, _, b in block_stats:
        n_neg = max(0, n_tot - n_pos)
        if n_pos > 0:
            # Balance positive-bearing blocks by positive count, then total count
            order = sorted(
                range(n_splits), key=lambda f: (int(fold_pos[f]), int(fold_tot[f]), f)
            )
        else:
            # Balance negative-only blocks by negative count, then total count
            order = sorted(
                range(n_splits), key=lambda f: (int(fold_neg[f]), int(fold_tot[f]), f)
            )
        chosen = order[0]
        block_to_fold[b] = chosen
        fold_pos[chosen] += n_pos
        fold_neg[chosen] += n_neg
        fold_tot[chosen] += n_tot

    folds = np.array([block_to_fold[str(b)] for b in b_arr], dtype=np.int64)
    assert_spatial_folds_disjoint(b_arr, folds)
    return folds


def assert_spatial_folds_disjoint(block_ids: np.ndarray, folds: np.ndarray) -> None:
    """Fail-closed invariant: no spatial block may appear in more than one CV fold."""
    seen: dict[str, int] = {}
    for b, f in zip(block_ids, folds):
        key = str(b)
        fi = int(f)
        prev = seen.get(key)
        if prev is not None and prev != fi:
            raise AssertionError(
                f"Spatial CV leakage detected: block {key!r} appears in both fold {prev} and fold {fi}."
            )
        seen[key] = fi


# ---------------------------------------------------------------------------
# Pure-NumPy fold-fit PCA, StandardScaler, Platt calibration, GBDT & Logistic
# ---------------------------------------------------------------------------


class FoldPCA:
    """Truncated SVD PCA fit strictly on training fold rows (zero validation leakage)."""

    def __init__(self, n_components: int) -> None:
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # (D, K)
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "FoldPCA":
        x = np.nan_to_num(np.asarray(x_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        n, d = x.shape
        self.mean_ = x.mean(axis=0, keepdims=True)
        xc = x - self.mean_
        k = max(1, min(self.n_components, n - 1, d))
        # Compact full_matrices=False SVD
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        self.components_ = vt[:k].T.copy()  # (D, k)
        # Pad with zeros if k < n_components (e.g. tiny synthetic unit test folds)
        if k < self.n_components:
            pad = np.zeros((d, self.n_components - k), dtype=np.float64)
            self.components_ = np.hstack([self.components_, pad])
        total_var = float(np.sum(s * s))
        self.explained_variance_ratio_ = (
            (s[:k] ** 2) / total_var if total_var > 1e-12 else np.zeros(k, dtype=np.float64)
        )
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        xa = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return ((xa - self.mean_) @ self.components_).astype(np.float32)


class FoldStandardScaler:
    """Zero-mean unit-variance scaler fit strictly inside a training fold."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "FoldStandardScaler":
        x = np.nan_to_num(np.asarray(x_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale_ = np.where(std > 1e-6, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        xa = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((xa - self.mean_) / self.scale_, -10.0, 10.0).astype(np.float32)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


class PureNumpyLogistic:
    """Deterministic L2-regularized Logistic Regression solved via damped Newton-IRLS."""

    def __init__(self, l2_reg: float = 1.0, max_iter: int = 40) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PureNumpyLogistic":
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        n, d = x64.shape
        x_aug = np.hstack([x64, np.ones((n, 1), dtype=np.float64)])
        w = np.zeros(d + 1, dtype=np.float64)
        # Initialize intercept to log-odds
        pos_rate = float(np.clip(np.mean(y64), 1e-4, 1.0 - 1e-4))
        w[-1] = math.log(pos_rate / (1.0 - pos_rate))

        reg_diag = np.full(d + 1, self.l2_reg, dtype=np.float64)
        reg_diag[-1] = 1e-6  # Do not shrink intercept

        for _ in range(self.max_iter):
            p = _sigmoid(x_aug @ w)
            wt = np.maximum(p * (1.0 - p), 1e-6)
            grad = x_aug.T @ (p - y64) + reg_diag * w
            # Exact damped Newton step: H = X^T diag(wt) X + diag(reg)
            hess = (x_aug.T * wt) @ x_aug + np.diag(reg_diag)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess + 1e-4 * np.eye(d + 1), grad, rcond=None)[0]
            w_new = w - step
            if float(np.max(np.abs(step))) < 1e-6:
                w = w_new
                break
            w = w_new

        self.coef_ = w[:-1].copy()
        self.intercept_ = float(w[-1])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        x64 = np.asarray(x, dtype=np.float64)
        return _sigmoid(x64 @ self.coef_ + self.intercept_).astype(np.float64)


class _Depth2Tree:
    """Fast deterministic depth-2 regression tree for pure-NumPy GBDT fallback."""

    def __init__(self, *, min_samples_leaf: int = 12, l2_reg: float = 2.0, max_bins: int = 16) -> None:
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.max_bins = max_bins
        self._root: dict[str, Any] = {}

    def _leaf_value(self, g: np.ndarray, h: np.ndarray) -> float:
        return float(-np.sum(g) / (np.sum(h) + self.l2_reg))

    def _fit_node(
        self,
        x: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        thresholds: list[np.ndarray],
        depth: int,
    ) -> dict[str, Any]:
        val = self._leaf_value(g, h)
        if depth >= 2 or len(g) < 2 * self.min_samples_leaf:
            return {"leaf": True, "val": val}

        g_tot = float(np.sum(g))
        h_tot = float(np.sum(h))
        base_score = (g_tot * g_tot) / (h_tot + self.l2_reg)
        best_gain = 1e-6
        best_feat = -1
        best_thr = 0.0

        for j, thrs in enumerate(thresholds):
            col = x[:, j]
            for thr in thrs:
                left = col <= thr
                nl = int(np.sum(left))
                nr = len(g) - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                gl = float(np.sum(g[left]))
                hl = float(np.sum(h[left]))
                gr = g_tot - gl
                hr = h_tot - hl
                gain = (gl * gl) / (hl + self.l2_reg) + (gr * gr) / (hr + self.l2_reg) - base_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thr = float(thr)

        if best_feat < 0:
            return {"leaf": True, "val": val}

        left_m = x[:, best_feat] <= best_thr
        right_m = ~left_m
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._fit_node(x[left_m], g[left_m], h[left_m], thresholds, depth + 1),
            "right": self._fit_node(x[right_m], g[right_m], h[right_m], thresholds, depth + 1),
        }

    def fit(self, x: np.ndarray, g: np.ndarray, h: np.ndarray, thresholds: list[np.ndarray]) -> "_Depth2Tree":
        self._root = self._fit_node(x, g, h, thresholds, depth=0)
        return self

    def _predict_node(self, node: dict[str, Any], x: np.ndarray) -> np.ndarray:
        if node["leaf"]:
            return np.full(len(x), node["val"], dtype=np.float64)
        out = np.empty(len(x), dtype=np.float64)
        left = x[:, node["feat"]] <= node["thr"]
        if np.any(left):
            out[left] = self._predict_node(node["left"], x[left])
        if np.any(~left):
            out[~left] = self._predict_node(node["right"], x[~left])
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._predict_node(self._root, x)


class PureNumpyHistGBDT:
    """Deterministic histogram-binned Newton GBDT (fallback when scikit-learn is absent)."""

    def __init__(
        self,
        *,
        n_estimators: int = 45,
        learning_rate: float = 0.08,
        min_samples_leaf: int = 12,
        l2_reg: float = 3.0,
        max_bins: int = 12,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.max_bins = max_bins
        self.base_score_: float = 0.0
        self.trees_: list[_Depth2Tree] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PureNumpyHistGBDT":
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        pos_rate = float(np.clip(np.mean(y64), 1e-4, 1.0 - 1e-4))
        self.base_score_ = math.log(pos_rate / (1.0 - pos_rate))
        raw = np.full(len(y64), self.base_score_, dtype=np.float64)

        qs = np.linspace(0.08, 0.92, self.max_bins)
        thresholds = [np.unique(np.quantile(x64[:, j], qs)) for j in range(x64.shape[1])]

        self.trees_ = []
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            g = p - y64
            h = np.maximum(p * (1.0 - p), 1e-4)
            tree = _Depth2Tree(
                min_samples_leaf=min(self.min_samples_leaf, max(3, len(y64) // 10)),
                l2_reg=self.l2_reg,
                max_bins=self.max_bins,
            ).fit(x64, g, h, thresholds)
            raw += self.learning_rate * tree.predict(x64)
            self.trees_.append(tree)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        raw = np.full(len(x64), self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict(x64)
        return _sigmoid(raw)


def _has_sklearn() -> bool:
    try:
        import sklearn.ensemble  # noqa: F401
        import sklearn.linear_model  # noqa: F401

        return True
    except ImportError:
        return False


def _fit_gbdt_model(x: np.ndarray, y: np.ndarray, *, seed: int = 42, use_sklearn: bool = True) -> Any:
    if use_sklearn and _has_sklearn():
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore[import-not-found]

        clf = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_depth=5,
            max_leaf_nodes=24,
            min_samples_leaf=25,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=seed,
        )
        clf.fit(x, y)
        return clf
    return PureNumpyHistGBDT(n_estimators=45, learning_rate=0.08, l2_reg=3.0).fit(x, y)


def _fit_logistic_model(x: np.ndarray, y: np.ndarray, *, seed: int = 42, use_sklearn: bool = True) -> Any:
    if use_sklearn and _has_sklearn():
        from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]

        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(x, y)
        return clf
    return PureNumpyLogistic(l2_reg=2.0, max_iter=40).fit(x, y)


def _predict_pos_prob(model: Any, x: np.ndarray) -> np.ndarray:
    probs = np.asarray(model.predict_proba(x), dtype=np.float64)
    if probs.ndim == 2:
        return probs[:, 1]
    return probs


def _platt_calibrate_1d(scores_train: np.ndarray, y_train: np.ndarray, scores_eval: np.ndarray) -> np.ndarray:
    """Fit 1D Platt logistic calibration strictly on training scores -> apply to eval scores."""
    sc_tr = np.nan_to_num(np.asarray(scores_train, dtype=np.float64), nan=0.0).reshape(-1, 1)
    sc_ev = np.nan_to_num(np.asarray(scores_eval, dtype=np.float64), nan=0.0).reshape(-1, 1)
    mu = float(sc_tr.mean())
    sd = float(sc_tr.std())
    sd = sd if sd > 1e-6 else 1.0
    cal = PureNumpyLogistic(l2_reg=0.1, max_iter=35).fit((sc_tr - mu) / sd, y_train)
    return cal.predict_proba((sc_ev - mu) / sd)


def _optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Find F1-maximizing probability threshold strictly on training-fold OOF predictions."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        pred = (p >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


# ---------------------------------------------------------------------------
# Exact classification, calibration, bootstrap, conformal & spatial metrics
# ---------------------------------------------------------------------------


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via rank / Mann-Whitney U statistic (C-accelerated via scipy when available)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    try:
        from scipy.stats import rankdata  # type: ignore[import-not-found]

        ranks = rankdata(s, method="average")
        sum_pos_ranks = float(np.sum(ranks[y == 1]))
    except ImportError:
        order = np.argsort(s, kind="mergesort")
        s_sorted = s[order]
        y_sorted = y[order]
        n = len(s)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s_sorted[j] == s_sorted[i]:
                j += 1
            ranks[i:j] = 0.5 * (i + 1 + j)
            i = j
        sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))

    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision (PR-AUC) matching sklearn's `average_precision_score`."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    # Keep only the last index for each distinct score value
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct, len(s_sorted) - 1]
    tp_t = tp[thresh_idx]
    fp_t = fp[thresh_idx]

    prec = tp_t / np.maximum(tp_t + fp_t, 1)
    rec = tp_t / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def compute_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, *, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Expected Calibration Error (ECE) + reliability diagram bin statistics."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": 0})
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / max(1, n)) * abs(acc - conf)
        bins_out.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "count": cnt,
                "mean_pred_prob": round(conf, 4),
                "observed_rate": round(acc, 4),
            }
        )
    return float(ece), bins_out


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float = 0.5,
    raw_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact ROC-AUC, PR-AUC, F1, Precision, Recall, Brier, ECE, and Confusion Matrix."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5), 0.0, 1.0)
    sc = p if raw_scores is None else np.nan_to_num(np.asarray(raw_scores, dtype=np.float64), nan=0.0)
    pred = (p >= threshold).astype(np.int64)

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y))
    ece, _ = compute_ece(y, p, n_bins=10)

    return {
        "n": int(len(y)),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(compute_roc_auc(y, sc), 4),
        "pr_auc": round(compute_pr_auc(y, sc), 4),
        "f1": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "accuracy": round(float(acc), 4),
        "brier_score": round(compute_brier_score(y, p), 4),
        "ece": round(float(ece), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def paired_block_bootstrap(
    y_true: np.ndarray,
    probs_arm: np.ndarray,
    probs_baseline: np.ndarray,
    block_ids: np.ndarray,
    *,
    thr_arm: float = 0.5,
    thr_base: float = 0.5,
    scores_arm: np.ndarray | None = None,
    scores_base: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """1,000-iteration paired spatial-block bootstrap (resampling 1 km UTM blocks)."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(probs_arm, dtype=np.float64)
    pb = np.asarray(probs_baseline, dtype=np.float64)
    sa = pa if scores_arm is None else np.asarray(scores_arm, dtype=np.float64)
    sb = pb if scores_base is None else np.asarray(scores_base, dtype=np.float64)

    # Pre-index structure indices per spatial block for fast vectorized sampling
    block_map: dict[str, np.ndarray] = {}
    for i, b in enumerate(block_ids):
        key = str(b)
        block_map.setdefault(key, [])  # type: ignore[arg-type]
        block_map[key].append(i)  # type: ignore[attr-defined]
    block_keys = sorted(block_map.keys())
    block_idx_lists = [np.asarray(block_map[k], dtype=np.int64) for k in block_keys]
    n_blocks = len(block_idx_lists)

    rng = np.random.default_rng(seed)
    auc_a = np.empty(n_bootstrap, dtype=np.float64)
    pr_a = np.empty(n_bootstrap, dtype=np.float64)
    f1_a = np.empty(n_bootstrap, dtype=np.float64)
    brier_a = np.empty(n_bootstrap, dtype=np.float64)
    d_auc = np.empty(n_bootstrap, dtype=np.float64)
    d_pr = np.empty(n_bootstrap, dtype=np.float64)
    d_f1 = np.empty(n_bootstrap, dtype=np.float64)

    for b_iter in range(n_bootstrap):
        sampled_blocks = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_idx_lists[bi] for bi in sampled_blocks])
        yb = y[idx]
        if np.all(yb == 0) or np.all(yb == 1):
            # Extremely rare degenerate resample -> keep point estimates
            idx = np.arange(len(y))
            yb = y

        aa = compute_roc_auc(yb, sa[idx])
        ab = compute_roc_auc(yb, sb[idx])
        pra = compute_pr_auc(yb, sa[idx])
        prb = compute_pr_auc(yb, sb[idx])

        pred_a = (pa[idx] >= thr_arm).astype(np.int64)
        tp_a = int(np.sum((pred_a == 1) & (yb == 1)))
        fp_a = int(np.sum((pred_a == 1) & (yb == 0)))
        fn_a = int(np.sum((pred_a == 0) & (yb == 1)))
        f1v_a = (2.0 * tp_a / (2 * tp_a + fp_a + fn_a)) if (2 * tp_a + fp_a + fn_a) > 0 else 0.0

        pred_b = (pb[idx] >= thr_base).astype(np.int64)
        tp_b = int(np.sum((pred_b == 1) & (yb == 1)))
        fp_b = int(np.sum((pred_b == 1) & (yb == 0)))
        fn_b = int(np.sum((pred_b == 0) & (yb == 1)))
        f1v_b = (2.0 * tp_b / (2 * tp_b + fp_b + fn_b)) if (2 * tp_b + fp_b + fn_b) > 0 else 0.0

        auc_a[b_iter] = aa
        pr_a[b_iter] = pra
        f1_a[b_iter] = f1v_a
        brier_a[b_iter] = float(np.mean((pa[idx] - yb) ** 2))
        d_auc[b_iter] = aa - ab
        d_pr[b_iter] = pra - prb
        d_f1[b_iter] = f1v_a - f1v_b

    def _ci(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    def _p_two_sided(diff_arr: np.ndarray) -> float:
        p_pos = float(np.mean(diff_arr <= 0.0))
        p_neg = float(np.mean(diff_arr >= 0.0))
        return round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 6)

    return {
        "n_bootstrap": int(n_bootstrap),
        "n_spatial_blocks": int(n_blocks),
        "roc_auc_ci95": _ci(auc_a),
        "pr_auc_ci95": _ci(pr_a),
        "f1_ci95": _ci(f1_a),
        "brier_ci95": _ci(brier_a),
        "delta_roc_auc_vs_dnbr": round(float(np.mean(d_auc)), 4),
        "delta_roc_auc_ci95": _ci(d_auc),
        "p_value_roc_auc_vs_dnbr": _p_two_sided(d_auc),
        "delta_pr_auc_vs_dnbr": round(float(np.mean(d_pr)), 4),
        "delta_pr_auc_ci95": _ci(d_pr),
        "p_value_pr_auc_vs_dnbr": _p_two_sided(d_pr),
        "delta_f1_vs_dnbr": round(float(np.mean(d_f1)), 4),
        "delta_f1_ci95": _ci(d_f1),
        "p_value_f1_vs_dnbr": _p_two_sided(d_f1),
    }


def fast_delong_auc_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired DeLong test (Sun & Xu 2014) for ROC-AUC difference `AUC(a) - AUC(b)`."""
    y = np.asarray(y_true, dtype=np.int64)
    sa = np.nan_to_num(np.asarray(scores_a, dtype=np.float64), nan=0.0)
    sb = np.nan_to_num(np.asarray(scores_b, dtype=np.float64), nan=0.0)
    pos = y == 1
    neg = y == 0
    m = int(np.sum(pos))
    n = int(np.sum(neg))
    if m < 2 or n < 2:
        return {"delta_auc": 0.0, "z_stat": 0.0, "p_value": 1.0}

    def _midranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        xs = x[order]
        nn = len(xs)
        ranks = np.empty(nn, dtype=np.float64)
        i = 0
        while i < nn:
            j = i + 1
            while j < nn and xs[j] == xs[i]:
                j += 1
            ranks[i:j] = 0.5 * (i + j + 1)
            i = j
        out = np.empty(nn, dtype=np.float64)
        out[order] = ranks
        return out

    def _structural(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        x_pos = scores[pos]
        x_neg = scores[neg]
        tx = _midranks(x_pos)
        ty = _midranks(x_neg)
        tz = _midranks(np.concatenate([x_pos, x_neg]))
        v10 = (tz[:m] - tx) / float(n)
        v01 = 1.0 - (tz[m:] - ty) / float(m)
        auc = float(np.mean(v10))
        return auc, v10, v01

    auc_a, v10_a, v01_a = _structural(sa)
    auc_b, v10_b, v01_b = _structural(sb)

    d10 = v10_a - v10_b
    d01 = v01_a - v01_b
    var_diff = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    delta = auc_a - auc_b
    if var_diff <= 1e-15:
        return {"delta_auc": round(delta, 4), "z_stat": 0.0, "p_value": 1.0}
    z = delta / math.sqrt(var_diff)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"delta_auc": round(delta, 4), "z_stat": round(z, 3), "p_value": float(f"{p:.3e}")}


def compute_morans_i_knn(
    xs_utm: np.ndarray,
    ys_utm: np.ndarray,
    residuals: np.ndarray,
    *,
    k: int = 8,
) -> float:
    """Compute k-NN Moran's I spatial autocorrelation statistic on out-of-fold residuals."""
    x = np.asarray(xs_utm, dtype=np.float64)
    y = np.asarray(ys_utm, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    n = len(r)
    if n <= k + 1:
        return 0.0
    z = r - np.mean(r)
    denom = float(np.sum(z * z))
    if denom < 1e-12:
        return 0.0

    # Chunked k-NN distance to keep memory O(chunk * N)
    num = 0.0
    w_sum = 0.0
    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dx = x[start:end, None] - x[None, :]
        dy = y[start:end, None] - y[None, :]
        d2 = dx * dx + dy * dy
        for local_i, global_i in enumerate(range(start, end)):
            d2[local_i, global_i] = np.inf
        nn_idx = np.argpartition(d2, kth=k, axis=1)[:, :k]
        num += float(np.sum(z[start:end, None] * z[nn_idx]))
        w_sum += float((end - start) * k)
    return round(float((n / w_sum) * (num / denom)), 4)


# ---------------------------------------------------------------------------
# Feature bundle & 6-arm deterministic spatial-block CV runner
# ---------------------------------------------------------------------------


@dataclass
class MultimodalFeatureTable:
    """All extracted structure-level features aligned 1-to-1 with CAL FIRE DINS rows."""

    structure_ids: np.ndarray
    lons: np.ndarray
    lats: np.ndarray
    xs_utm: np.ndarray
    ys_utm: np.ndarray
    block_ids: np.ndarray
    spatial_folds: np.ndarray
    label_destroyed: np.ndarray  # 1=Destroyed, 0=No Damage, -1=Other/Inaccessible
    damage_raw: np.ndarray
    # NAIP 0.6 m
    emb_naip_diff: np.ndarray  # (N, 1024) float32 = emb_roof_post - emb_roof_pre (or CLS diff)
    clay_naip_cos_dist: np.ndarray
    clay_naip_l2_diff: np.ndarray
    naip_dnir: np.ndarray
    naip_dndvi: np.ndarray
    naip_rgb_l1: np.ndarray
    naip_texture_shift: np.ndarray
    naip_ring_dnir: np.ndarray
    naip_ring_dndvi: np.ndarray
    naip_ring_rgb_l1: np.ndarray
    naip_valid: np.ndarray
    # Sentinel-2 10 m
    emb_s2_diff: np.ndarray  # (N, 1024) float32 = emb_post - emb_pre
    clay_s2_cos_dist: np.ndarray
    dnbr: np.ndarray
    rdnbr: np.ndarray
    rbr: np.ndarray
    dndvi: np.ndarray
    dndmi: np.ndarray
    dswir2: np.ndarray
    pre_ndvi: np.ndarray
    post_ndvi: np.ndarray
    scl_cloud_frac: np.ndarray
    # Sentinel-1 10 m SAR
    dvh_db: np.ndarray
    dvv_db: np.ndarray
    dvh_vv_ratio: np.ndarray
    drvi: np.ndarray
    pre_vh_db: np.ndarray
    # USGS 3DEP 10 m DEM
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_sin: np.ndarray
    aspect_cos: np.ndarray
    tpi_90m: np.ndarray
    # Optional Dual-Ring Clay spatial-token cosine distances & Neighborhood ring
    clay_naip_roof_cos_dist: np.ndarray | None = None
    clay_naip_ring_cos_dist: np.ndarray | None = None
    clay_naip_nbhd_cos_dist: np.ndarray | None = None
    # Optional 10 m S1 SAR Clay, April-2020 2 m LiDAR HAG, LANDFIRE LF2016
    clay_s1_cos_dist: np.ndarray | None = None
    lidar_hag_m: np.ndarray | None = None
    lidar_hag_ring_m: np.ndarray | None = None
    lf_cc: np.ndarray | None = None
    lf_cbd: np.ndarray | None = None
    lf_ch: np.ndarray | None = None
    lf_fbfm40: np.ndarray | None = None
    # Optional second independent foundation model (DOFA-Large, Arm 7)
    dofa_naip_cos_dist: np.ndarray | None = None
    dofa_naip_roof_cos_dist: np.ndarray | None = None
    dofa_emb_roof_diff: np.ndarray | None = None  # (N, 1024) float32


@dataclass
class FusionEvaluationOutput:
    scorecard: dict[str, Any]
    arm_probs_all: dict[str, np.ndarray]  # length N (all structures)
    conformal_set_all: np.ndarray  # length N ("destroyed" | "intact" | "uncertain_review")
    arm6_threshold: float
    canopy_stratum_all: np.ndarray  # length N ("closed_redwood_canopy" | "open_moderate_wui")


def _build_fold_design_matrices(
    ft: MultimodalFeatureTable,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    naip_pca_k: int = 32,
    s2_pca_k: int = 16,
    include_dofa: bool = False,
    dofa_pca_k: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[int]], list[str]]:
    """Construct leakage-free standardized design matrices fit STRICTLY on `train_idx`."""
    # Fit PCA strictly on training fold embedding differences
    naip_pca = FoldPCA(n_components=naip_pca_k).fit(ft.emb_naip_diff[train_idx])
    s2_pca = FoldPCA(n_components=s2_pca_k).fit(ft.emb_s2_diff[train_idx])

    naip_pca_tr = naip_pca.transform(ft.emb_naip_diff[train_idx])
    naip_pca_ev = naip_pca.transform(ft.emb_naip_diff[eval_idx])
    s2_pca_tr = s2_pca.transform(ft.emb_s2_diff[train_idx])
    s2_pca_ev = s2_pca.transform(ft.emb_s2_diff[eval_idx])

    has_dofa = bool(
        include_dofa
        and ft.dofa_emb_roof_diff is not None
        and ft.dofa_naip_cos_dist is not None
        and ft.dofa_naip_roof_cos_dist is not None
    )
    if has_dofa:
        assert ft.dofa_emb_roof_diff is not None
        dofa_pca = FoldPCA(n_components=dofa_pca_k).fit(ft.dofa_emb_roof_diff[train_idx])
        dofa_pca_tr = dofa_pca.transform(ft.dofa_emb_roof_diff[train_idx])
        dofa_pca_ev = dofa_pca.transform(ft.dofa_emb_roof_diff[eval_idx])
    else:
        dofa_pca_tr = np.zeros((len(train_idx), 0), dtype=np.float32)
        dofa_pca_ev = np.zeros((len(eval_idx), 0), dtype=np.float32)

    roof_cos = (
        ft.clay_naip_roof_cos_dist
        if ft.clay_naip_roof_cos_dist is not None
        else ft.clay_naip_cos_dist
    )
    ring_cos = (
        ft.clay_naip_ring_cos_dist
        if ft.clay_naip_ring_cos_dist is not None
        else ft.clay_naip_cos_dist
    )
    nbhd_cos = (
        ft.clay_naip_nbhd_cos_dist
        if ft.clay_naip_nbhd_cos_dist is not None
        else ft.clay_naip_cos_dist
    )
    s1_clay = (
        ft.clay_s1_cos_dist
        if ft.clay_s1_cos_dist is not None
        else np.zeros_like(ft.dvh_db)
    )
    has_canopy_struct = bool(
        (ft.lidar_hag_m is not None and np.any(ft.lidar_hag_m > 0))
        or (ft.lf_cc is not None and np.any(ft.lf_cc > 0))
    )

    def _stack(idx: np.ndarray, npca: np.ndarray, spca: np.ndarray, dpca: np.ndarray) -> np.ndarray:
        naip_clay_scalars = np.column_stack(
            [
                ft.clay_naip_cos_dist[idx],
                roof_cos[idx],
                ring_cos[idx],
                nbhd_cos[idx],
                ft.clay_naip_l2_diff[idx],
            ]
        )
        naip_rad = np.column_stack(
            [
                ft.naip_dnir[idx],
                ft.naip_dndvi[idx],
                ft.naip_rgb_l1[idx],
                ft.naip_texture_shift[idx],
                ft.naip_ring_dnir[idx],
                ft.naip_ring_dndvi[idx],
                ft.naip_ring_rgb_l1[idx],
            ]
        )
        s2_spec = np.column_stack(
            [
                ft.dnbr[idx],
                ft.rdnbr[idx],
                ft.rbr[idx],
                ft.dndvi[idx],
                ft.dndmi[idx],
                ft.dswir2[idx],
                ft.pre_ndvi[idx],
                ft.post_ndvi[idx],
                ft.scl_cloud_frac[idx],
            ]
        )
        s2_clay_scalar = ft.clay_s2_cos_dist[idx].reshape(-1, 1)
        sar_cols = np.column_stack(
            [
                ft.dvh_db[idx],
                ft.dvv_db[idx],
                ft.dvh_vv_ratio[idx],
                ft.drvi[idx],
                ft.pre_vh_db[idx],
                s1_clay[idx],
            ]
        )
        dem_cols = np.column_stack(
            [
                ft.elevation_m[idx],
                ft.slope_deg[idx],
                ft.aspect_sin[idx],
                ft.aspect_cos[idx],
                ft.tpi_90m[idx],
            ]
        )
        blocks = [naip_clay_scalars, npca, naip_rad, s2_spec, s2_clay_scalar, spca, sar_cols, dem_cols]
        if has_canopy_struct:
            zeros = np.zeros(len(idx), dtype=np.float32)
            blocks.append(
                np.column_stack(
                    [
                        ft.lidar_hag_m[idx] if ft.lidar_hag_m is not None else zeros,
                        ft.lidar_hag_ring_m[idx] if ft.lidar_hag_ring_m is not None else zeros,
                        ft.lf_cc[idx] if ft.lf_cc is not None else zeros,
                        ft.lf_cbd[idx] if ft.lf_cbd is not None else zeros,
                        ft.lf_ch[idx] if ft.lf_ch is not None else zeros,
                    ]
                )
            )
        if has_dofa:
            assert ft.dofa_naip_cos_dist is not None and ft.dofa_naip_roof_cos_dist is not None
            blocks.append(
                np.column_stack([ft.dofa_naip_cos_dist[idx], ft.dofa_naip_roof_cos_dist[idx]])
            )
            blocks.append(dpca)
        return np.hstack(blocks).astype(np.float32)

    x_tr_raw = _stack(train_idx, naip_pca_tr, s2_pca_tr, dofa_pca_tr)
    x_ev_raw = _stack(eval_idx, naip_pca_ev, s2_pca_ev, dofa_pca_ev)

    scaler = FoldStandardScaler().fit(x_tr_raw)
    x_tr = scaler.transform(x_tr_raw)
    x_ev = scaler.transform(x_ev_raw)

    # Track exact column slices per modality for permutation feature importance
    c = 0
    modality_cols: dict[str, list[int]] = {}
    col_names: list[str] = []

    def _reg(mod: str, names: list[str]) -> None:
        nonlocal c
        modality_cols[mod] = list(range(c, c + len(names)))
        col_names.extend(names)
        c += len(names)

    _reg(
        "naip_06m_clay",
        [
            "clay_naip_cos_dist",
            "clay_naip_roof_cos_dist",
            "clay_naip_ring_cos_dist",
            "clay_naip_nbhd_cos_dist",
            "clay_naip_l2_diff",
        ]
        + [f"naip_pca_{i}" for i in range(naip_pca_k)],
    )
    _reg(
        "naip_06m_radiometrics",
        [
            "naip_dnir",
            "naip_dndvi",
            "naip_rgb_l1",
            "naip_texture_shift",
            "naip_ring_dnir",
            "naip_ring_dndvi",
            "naip_ring_rgb_l1",
        ],
    )
    _reg(
        "s2_10m_spectral",
        ["dnbr", "rdnbr", "rbr", "dndvi", "dndmi", "dswir2", "pre_ndvi", "post_ndvi", "scl_cloud_frac"],
    )
    _reg("s2_10m_clay", ["clay_s2_cos_dist"] + [f"s2_pca_{i}" for i in range(s2_pca_k)])
    _reg("s1_10m_sar", ["dvh_db", "dvv_db", "dvh_vv_ratio", "drvi", "pre_vh_db", "clay_s1_cos_dist"])
    _reg("dem_10m_3dep", ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "tpi_90m"])
    if has_canopy_struct:
        _reg(
            "canopy_3d_lidar_landfire",
            ["lidar_hag_m", "lidar_hag_ring_m", "lf_cc", "lf_cbd", "lf_ch"],
        )
    if has_dofa:
        _reg(
            "dofa_06m_fm",
            ["dofa_naip_cos_dist", "dofa_naip_roof_cos_dist"]
            + [f"dofa_pca_{i}" for i in range(dofa_pca_k)],
        )

    return x_tr, x_ev, modality_cols, col_names


def _nested_calibrated_stack_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    block_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    seed: int = 42,
    use_sklearn: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, Any, Any, PureNumpyLogistic]:
    """Fit HistGBDT + L2 Logistic + nested spatial-CV calibrated stacking strictly inside train fold.

    Returns:
        (p_stack_ev, p_gbdt_ev, p_log_ev, p_stack_tr_oof, conformal_q_hat, opt_thr, gbdt, log, meta)
    """
    n_tr = len(y_tr)
    # 3-fold inner spatial split strictly inside training fold for leakage-free stacking & conformal calibration
    uniq_inner = sorted(set(str(b) for b in block_tr))
    inner_splits = min(3, max(2, len(uniq_inner)))
    inner_folds = assign_stratified_spatial_folds(block_tr, y_tr, n_splits=inner_splits, seed=seed + 100)

    oof_gbdt = np.zeros(n_tr, dtype=np.float64)
    oof_log = np.zeros(n_tr, dtype=np.float64)
    for k_in in range(inner_splits):
        im_val = inner_folds == k_in
        im_tr = ~im_val
        if np.sum(y_tr[im_tr] == 1) == 0 or np.sum(y_tr[im_tr] == 0) == 0:
            oof_gbdt[im_val] = float(np.mean(y_tr))
            oof_log[im_val] = float(np.mean(y_tr))
            continue
        m_g = _fit_gbdt_model(x_tr[im_tr], y_tr[im_tr], seed=seed + k_in, use_sklearn=use_sklearn)
        m_l = _fit_logistic_model(x_tr[im_tr], y_tr[im_tr], seed=seed + k_in, use_sklearn=use_sklearn)
        oof_gbdt[im_val] = _predict_pos_prob(m_g, x_tr[im_val])
        oof_log[im_val] = _predict_pos_prob(m_l, x_tr[im_val])

    # Convert inner OOF probabilities to log-odds for well-calibrated stacking meta-learner
    def _logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(pc / (1.0 - pc))

    meta_x_tr = np.column_stack([_logit(oof_gbdt), _logit(oof_log)])
    meta = PureNumpyLogistic(l2_reg=0.5, max_iter=40).fit(meta_x_tr, y_tr)
    oof_stack = meta.predict_proba(meta_x_tr)

    # Fit Platt calibration on inner OOF for standalone GBDT and standalone Logistic
    gbdt_full = _fit_gbdt_model(x_tr, y_tr, seed=seed, use_sklearn=use_sklearn)
    log_full = _fit_logistic_model(x_tr, y_tr, seed=seed, use_sklearn=use_sklearn)

    raw_gbdt_ev = _predict_pos_prob(gbdt_full, x_ev)
    raw_log_ev = _predict_pos_prob(log_full, x_ev)

    p_gbdt_ev = _platt_calibrate_1d(_logit(oof_gbdt), y_tr, _logit(raw_gbdt_ev))
    p_log_ev = _platt_calibrate_1d(_logit(oof_log), y_tr, _logit(raw_log_ev))
    p_stack_ev = meta.predict_proba(np.column_stack([_logit(raw_gbdt_ev), _logit(raw_log_ev)]))

    # Split-Conformal quantile at alpha=0.10 (90% distribution-free coverage) on inner OOF nonconformity scores
    # Nonconformity score s_i = 1 - p_hat(y_i)
    nonconf = np.where(y_tr == 1, 1.0 - oof_stack, oof_stack)
    alpha = 0.10
    q_level = min(1.0, math.ceil((n_tr + 1) * (1.0 - alpha)) / float(n_tr))
    q_hat = float(np.quantile(nonconf, q_level))

    opt_thr = _optimal_f1_threshold(y_tr, oof_stack)
    return p_stack_ev, p_gbdt_ev, p_log_ev, oof_stack, q_hat, opt_thr, gbdt_full, log_full, meta


def classify_canopy_stratum(
    pre_ndvi: np.ndarray,
    pre_vh_db: np.ndarray,
    *,
    lidar_hag_m: np.ndarray | None = None,
) -> np.ndarray:
    """Stratify structures into Closed Coastal Redwood Canopy vs. Open/Moderate WUI.

    Uses April-2020 2 m USGS 3DEP LiDAR HAG (>= 12 m canopy height) when available,
    combined with pre-fire optical canopy density (`pre_ndvi >= 0.60`) and C-band SAR
    cross-pol volume backscatter (`pre_vh_db >= p40`).
    """
    vh_cut = float(np.percentile(pre_vh_db, 40.0)) if len(pre_vh_db) else -18.0
    optical_sar_redwood = (pre_ndvi >= 0.60) & (pre_vh_db >= vh_cut)
    if lidar_hag_m is not None and np.any(lidar_hag_m > 0):
        is_redwood = (lidar_hag_m >= 12.0) | optical_sar_redwood
    else:
        is_redwood = optical_sar_redwood
    return np.where(is_redwood, "closed_redwood_canopy", "open_moderate_wui")


def _parse_ordinal_dins_labels(damage_raw: np.ndarray, label_destroyed: np.ndarray) -> np.ndarray:
    """Map CAL FIRE DINS DAMAGE strings to 5-class ordinal targets: 0..4 (-1 for Inaccessible)."""
    out = np.full(len(damage_raw), -1, dtype=np.int64)
    for i, (raw, bin_lbl) in enumerate(zip(damage_raw, label_destroyed)):
        s = str(raw).strip().lower()
        if "inaccessible" in s:
            out[i] = -1
        elif "destroyed" in s:
            out[i] = 4
        elif "major" in s:
            out[i] = 3
        elif "minor" in s:
            out[i] = 2
        elif "affected" in s:
            out[i] = 1
        elif "no damage" in s:
            out[i] = 0
        elif int(bin_lbl) == 1:
            out[i] = 4
        elif int(bin_lbl) == 0:
            out[i] = 0
    return out


def compute_quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, *, n_classes: int = 5) -> float:
    """Exact Quadratic Weighted Kappa (QWK) for 5-class ordinal CAL FIRE DINS severity."""
    yt = np.clip(np.asarray(y_true, dtype=np.int64), 0, n_classes - 1)
    yp = np.clip(np.asarray(y_pred, dtype=np.int64), 0, n_classes - 1)
    n = len(yt)
    if n == 0:
        return 0.0
    o_mat = np.zeros((n_classes, n_classes), dtype=np.float64)
    for a, b in zip(yt, yp):
        o_mat[a, b] += 1.0
    hist_t = np.bincount(yt, minlength=n_classes).astype(np.float64)
    hist_p = np.bincount(yp, minlength=n_classes).astype(np.float64)
    e_mat = np.outer(hist_t, hist_p) / float(n)
    idx = np.arange(n_classes, dtype=np.float64)
    w_mat = ((idx[:, None] - idx[None, :]) ** 2) / float((n_classes - 1) ** 2)
    denom = float(np.sum(w_mat * e_mat))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum(w_mat * o_mat) / denom)


def _run_ordinal_dins_head(
    ft: MultimodalFeatureTable,
    *,
    seed: int = 42,
    naip_pca_k: int = 32,
    s2_pca_k: int = 16,
    use_sklearn: bool = True,
) -> dict[str, Any]:
    """Frank-Hall cumulative ordinal DINS classifier across 1 km spatial-block 5-fold CV."""
    y_ord_all = _parse_ordinal_dins_labels(ft.damage_raw, ft.label_destroyed)
    ord_mask = y_ord_all >= 0
    ord_idx = np.flatnonzero(ord_mask)
    if len(ord_idx) < 20:
        return {"n_ordinal_evaluated": int(len(ord_idx)), "available": False}

    y_ord = y_ord_all[ord_idx]
    folds_ord = ft.spatial_folds[ord_idx].astype(np.int64)
    unique_folds = sorted(int(f) for f in set(folds_ord.tolist()))
    oof_expected = np.zeros(len(ord_idx), dtype=np.float64)
    oof_pred_cls = np.zeros(len(ord_idx), dtype=np.int64)

    for fold_id in unique_folds:
        val_loc = np.flatnonzero(folds_ord == fold_id)
        tr_loc = np.flatnonzero(folds_ord != fold_id)
        tr_glob = ord_idx[tr_loc]
        val_glob = ord_idx[val_loc]

        x_tr, x_val, _, _ = _build_fold_design_matrices(
            ft, tr_glob, val_glob, naip_pca_k=naip_pca_k, s2_pca_k=s2_pca_k
        )
        y_tr = y_ord[tr_loc]

        # 4 cumulative binary classifiers: P(Y >= k) for k in {1, 2, 3, 4}
        cum_probs = np.zeros((len(val_loc), 4), dtype=np.float64)
        for ci, thr_k in enumerate((1, 2, 3, 4)):
            yb = (y_tr >= thr_k).astype(np.int64)
            if np.all(yb == 0) or np.all(yb == 1):
                cum_probs[:, ci] = float(np.mean(yb))
            else:
                clf = _fit_logistic_model(x_tr, yb, seed=seed + fold_id + ci, use_sklearn=use_sklearn)
                cum_probs[:, ci] = _predict_pos_prob(clf, x_val)

        # Enforce monotonicity: P(Y>=1) >= P(Y>=2) >= P(Y>=3) >= P(Y>=4)
        for ci in range(1, 4):
            cum_probs[:, ci] = np.minimum(cum_probs[:, ci], cum_probs[:, ci - 1])

        # Expected ordinal score E[Y] = sum_{k=1}^4 P(Y >= k)
        exp_val = np.sum(cum_probs, axis=1)
        oof_expected[val_loc] = exp_val
        oof_pred_cls[val_loc] = np.clip(np.round(exp_val), 0, 4).astype(np.int64)

    qwk = compute_quadratic_weighted_kappa(y_ord, oof_pred_cls, n_classes=5)
    mae = float(np.mean(np.abs(y_ord.astype(np.float64) - oof_expected)))
    class_counts = {str(c): int(np.sum(y_ord == c)) for c in range(5)}
    return {
        "available": True,
        "method": "frank_hall_cumulative_ordinal_5class",
        "classes": ["No Damage (0)", "Affected (1)", "Minor (2)", "Major (3)", "Destroyed (4)"],
        "n_ordinal_evaluated": int(len(ord_idx)),
        "class_counts": class_counts,
        "quadratic_weighted_kappa": round(qwk, 4),
        "ordinal_mae": round(mae, 4),
    }


def _tag_failure_root_cause(
    *,
    is_fp: bool,
    pre_ndvi: float,
    clay_naip_cos: float,
    dnbr: float,
    dvh_db: float,
    slope_deg: float,
    naip_valid: bool,
) -> str:
    """Assign an honest, physically grounded root-cause hypothesis to an FP or FN structure."""
    if not naip_valid:
        return "Missing/edge 0.6 m NAIP coverage — relied solely on 10 m sensors"
    if is_fp:
        if clay_naip_cos > 0.25 and dnbr < 0.15:
            return "Post-fire 2022 NAIP site clearing/regrading/regrowth shift despite low immediate Oct 2020 S2 dNBR"
        if pre_ndvi >= 0.60 and dnbr >= 0.25:
            return "Surrounding coastal redwood crown scorch drove high 10 m dNBR while structure survived (defensible space / fire-hardened roof)"
        if slope_deg >= 20.0 and abs(dvh_db) > 1.5:
            return "Steep canyon terrain / SAR layover & adjacent parcel burn spillover"
        return "Adjacent structure/vegetation combustion within 10-30 m WUI context despite surviving roof"
    else:
        if pre_ndvi >= 0.60 and clay_naip_cos < 0.18:
            return "Dense coastal redwood canopy occlusion obscuring roof footprint in overhead 0.6 m NAIP & optical S2"
        if dnbr < 0.12 and clay_naip_cos < 0.20:
            return "Interior/ember ignition structure loss with minimal surrounding canopy burn (low 10 m dNBR) or rebuilt/re-roofed by May 2022 NAIP"
        if slope_deg >= 22.0:
            return "Steep canyon topographic shadow attenuating optical/SAR change signal"
        return "Moderate mixed-pixel signal near decision boundary (possible partial reconstruction by 2022 NAIP)"


def evaluate_landscape_perimeter(
    grid_fused_severity: np.ndarray,
    grid_dnbr: np.ndarray,
    grid_valid_mask: np.ndarray,
    perimeter_mask: np.ndarray,
    *,
    mtbs_severity: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute landscape burn perimeter IoU, Precision, Recall, F1 vs. official CZU perimeter."""
    valid = np.asarray(grid_valid_mask, dtype=bool)
    gt = np.asarray(perimeter_mask, dtype=bool) & valid

    def _mask_metrics(pred_bin: np.ndarray) -> dict[str, Any]:
        p = pred_bin & valid
        inter = int(np.sum(p & gt))
        union = int(np.sum(p | gt))
        pred_tot = int(np.sum(p))
        gt_tot = int(np.sum(gt))
        iou = inter / union if union > 0 else 0.0
        prec = inter / pred_tot if pred_tot > 0 else 0.0
        rec = inter / gt_tot if gt_tot > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "iou": round(float(iou), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "predicted_acres": round(pred_tot * 100.0 / 4046.8564224, 1),
            "official_acres": round(gt_tot * 100.0 / 4046.8564224, 1),
        }

    # Standard USGS dNBR low-burn threshold (dNBR >= 0.10) vs. fused probability >= 0.35
    dnbr_m = _mask_metrics(grid_dnbr >= 0.10)
    fused_m = _mask_metrics(grid_fused_severity >= 0.35)
    out: dict[str, Any] = {
        "official_perimeter_pixels": int(np.sum(gt)),
        "dnbr_threshold_0_10": dnbr_m,
        "fused_burn_threshold_0_35": fused_m,
    }

    if mtbs_severity is not None and mtbs_severity.shape == grid_fused_severity.shape:
        # USGS MTBS thematic classes: 1=Unburned/Low, 2=Low, 3=Moderate, 4=High
        mtbs = np.asarray(mtbs_severity, dtype=np.int32)
        m_valid = valid & np.isin(mtbs, (1, 2, 3, 4))
        if np.any(m_valid):
            gt_cls = mtbs[m_valid]
            # Bin continuous fused severity [0,1] into 4 ordinal classes matching MTBS quantiles/thresholds
            sev = grid_fused_severity[m_valid]
            pred_cls = np.digitize(sev, bins=[0.20, 0.45, 0.72]) + 1
            n_m = len(gt_cls)
            po = float(np.mean(pred_cls == gt_cls))
            pe = sum(
                float(np.mean(pred_cls == c)) * float(np.mean(gt_cls == c)) for c in (1, 2, 3, 4)
            )
            kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-9 else 0.0
            f1s = []
            for c in (1, 2, 3, 4):
                tp = int(np.sum((pred_cls == c) & (gt_cls == c)))
                fp = int(np.sum((pred_cls == c) & (gt_cls != c)))
                fn = int(np.sum((pred_cls != c) & (gt_cls == c)))
                d = 2 * tp + fp + fn
                f1s.append((2.0 * tp / d) if d > 0 else 0.0)
            out["mtbs_4class"] = {
                "n_pixels": int(n_m),
                "cohens_kappa": round(float(kappa), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                "overall_accuracy": round(float(po), 4),
            }
    return out


def run_spatial_cv_ablation(
    ft: MultimodalFeatureTable,
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
    naip_pca_k: int = 32,
    s2_pca_k: int = 16,
    use_sklearn: bool = True,
) -> FusionEvaluationOutput:
    """Run deterministic 6-arm 1 km spatial-block 5-fold CV evaluation."""
    n_all = len(ft.label_destroyed)
    labeled_mask = np.isin(ft.label_destroyed, (0, 1))
    labeled_idx = np.flatnonzero(labeled_mask)
    unlabeled_idx = np.flatnonzero(~labeled_mask)
    y_lab = ft.label_destroyed[labeled_idx].astype(np.int64)
    blocks_lab = ft.block_ids[labeled_idx]
    folds_lab = ft.spatial_folds[labeled_idx].astype(np.int64)

    # Fail-closed leakage verification before any model sees a single label
    assert_spatial_folds_disjoint(ft.block_ids, ft.spatial_folds)
    unique_folds = sorted(int(f) for f in set(folds_lab.tolist()))
    if len(unique_folds) < 2:
        raise ValueError(f"Expected >= 2 spatial CV folds; got {unique_folds}.")

    sklearn_active = bool(use_sklearn and _has_sklearn())
    model_backend = (
        "sklearn-histgbdt+logistic-calibrated-stack"
        if sklearn_active
        else "numpy-histgbdt+logistic-calibrated-stack"
    )

    # Precompute Heuristic Lahaina Formula (0.65 Clay + 0.35 dNBR) raw score
    clay_s2_cal = np.clip(np.sqrt(np.maximum(ft.clay_s2_cos_dist, 0.0) * 2.2), 0.0, 1.0)
    dnbr_norm = np.clip((ft.dnbr - 0.05) / 0.80, 0.0, 1.0)
    lahaina_raw = (0.65 * clay_s2_cal + 0.35 * dnbr_norm).astype(np.float64)

    sar_all = np.column_stack([ft.dvh_db, ft.dvv_db, ft.dvh_vv_ratio, ft.drvi, ft.pre_vh_db]).astype(
        np.float32
    )

    has_dofa = bool(
        ft.dofa_emb_roof_diff is not None
        and ft.dofa_naip_cos_dist is not None
        and ft.dofa_naip_roof_cos_dist is not None
    )
    arm_keys_list = [
        "arm1_s2_dnbr",
        "arm2_s1_sar",
        "arm3_s2_clay_zeroshot",
        "arm4_naip_clay_zeroshot",
        "arm5_heuristic_lahaina",
        "arm5b_immediate_2020_only",
        "arm6_multimodal_fusion",
    ]
    if has_dofa:
        arm_keys_list.append("arm7_multifm_clay_dofa")
    arm_keys = tuple(arm_keys_list)
    arm_labels = {
        "arm1_s2_dnbr": "Arm 1: 10m Sentinel-2 dNBR Only",
        "arm2_s1_sar": "Arm 2: 10m Sentinel-1 C-Band SAR Only",
        "arm3_s2_clay_zeroshot": "Arm 3: Zero-Shot 10m Sentinel-2 Clay v1.5",
        "arm4_naip_clay_zeroshot": "Arm 4: Zero-Shot 0.6m NAIP Clay v1.5 (Roof-Core Tokens)",
        "arm5_heuristic_lahaina": "Arm 5: Heuristic Lahaina Formula (0.65 Clay + 0.35 dNBR)",
        "arm5b_immediate_2020_only": "Arm 5b: Immediate-2020-Only Multi-Modal (Oct-2020 S2 + Sep-2020 S1 SAR + Apr-2020 LiDAR/3DEP — ZERO 2022 NAIP)",
        "arm6_multimodal_fusion": "Arm 6: Best-of-Breed Multi-Modal Fusion (0.6m NAIP Clay + 10m S2 + 10m S1 SAR + 3DEP/LiDAR)",
        "arm7_multifm_clay_dofa": "Arm 7: Multi-FM Ensemble (Clay v1.5 + DOFA-Large + S2 + S1 SAR + 3DEP/LiDAR)",
    }

    canopy_all = classify_canopy_stratum(
        ft.pre_ndvi, ft.pre_vh_db, lidar_hag_m=ft.lidar_hag_m
    )
    canopy_lab = canopy_all[labeled_idx]

    oof_probs: dict[str, np.ndarray] = {k: np.zeros(len(labeled_idx), dtype=np.float64) for k in arm_keys}
    oof_raw: dict[str, np.ndarray] = {k: np.zeros(len(labeled_idx), dtype=np.float64) for k in arm_keys}
    oof_arm6_gbdt = np.zeros(len(labeled_idx), dtype=np.float64)
    oof_arm6_log = np.zeros(len(labeled_idx), dtype=np.float64)
    conformal_sets_lab = np.empty(len(labeled_idx), dtype=object)

    # Also store fold thresholds, Mondrian conformal quantiles, & unlabeled ensemble predictions
    fold_thrs: dict[str, list[float]] = {k: [] for k in arm_keys}
    unlab_probs_accum: dict[str, np.ndarray] = {
        k: np.zeros(len(unlabeled_idx), dtype=np.float64) for k in arm_keys
    }
    unlab_qhat_list: list[float] = []
    mondrian_qhat_lists: dict[str, list[float]] = {
        "closed_redwood_canopy": [],
        "open_moderate_wui": [],
    }

    # Permutation importance accumulation across held-out folds
    perm_drops_by_mod: dict[str, list[float]] = {}
    perm_rng = np.random.default_rng(seed + 777)

    for fold_id in unique_folds:
        val_loc = np.flatnonzero(folds_lab == fold_id)
        tr_loc = np.flatnonzero(folds_lab != fold_id)
        val_glob = labeled_idx[val_loc]
        tr_glob = labeled_idx[tr_loc]

        # Explicit per-fold spatial disjointness guard
        tr_blocks = set(str(b) for b in ft.block_ids[tr_glob])
        val_blocks = set(str(b) for b in ft.block_ids[val_glob])
        assert tr_blocks.isdisjoint(val_blocks), f"Spatial block leakage in fold {fold_id}!"

        y_tr = ft.label_destroyed[tr_glob].astype(np.int64)
        y_val = ft.label_destroyed[val_glob].astype(np.int64)

        # --- Arm 1: 10m Sentinel-2 dNBR Only ---
        p1_tr = _platt_calibrate_1d(ft.dnbr[tr_glob], y_tr, ft.dnbr[tr_glob])
        p1_val = _platt_calibrate_1d(ft.dnbr[tr_glob], y_tr, ft.dnbr[val_glob])
        oof_probs["arm1_s2_dnbr"][val_loc] = p1_val
        oof_raw["arm1_s2_dnbr"][val_loc] = ft.dnbr[val_glob]
        fold_thrs["arm1_s2_dnbr"].append(_optimal_f1_threshold(y_tr, p1_tr))
        if len(unlabeled_idx):
            unlab_probs_accum["arm1_s2_dnbr"] += _platt_calibrate_1d(
                ft.dnbr[tr_glob], y_tr, ft.dnbr[unlabeled_idx]
            )

        # --- Arm 2: 10m Sentinel-1 C-Band SAR Only ---
        sar_sc = FoldStandardScaler().fit(sar_all[tr_glob])
        sar_tr = sar_sc.transform(sar_all[tr_glob])
        sar_val = sar_sc.transform(sar_all[val_glob])
        sar_clf = _fit_gbdt_model(sar_tr, y_tr, seed=seed + fold_id, use_sklearn=sklearn_active)
        p2_tr = _predict_pos_prob(sar_clf, sar_tr)
        p2_val = _predict_pos_prob(sar_clf, sar_val)
        oof_probs["arm2_s1_sar"][val_loc] = p2_val
        oof_raw["arm2_s1_sar"][val_loc] = p2_val
        fold_thrs["arm2_s1_sar"].append(_optimal_f1_threshold(y_tr, p2_tr))
        if len(unlabeled_idx):
            unlab_probs_accum["arm2_s1_sar"] += _predict_pos_prob(
                sar_clf, sar_sc.transform(sar_all[unlabeled_idx])
            )

        # --- Arm 3: Zero-Shot 10m Sentinel-2 Clay v1.5 ---
        p3_tr = _platt_calibrate_1d(
            ft.clay_s2_cos_dist[tr_glob], y_tr, ft.clay_s2_cos_dist[tr_glob]
        )
        p3_val = _platt_calibrate_1d(
            ft.clay_s2_cos_dist[tr_glob], y_tr, ft.clay_s2_cos_dist[val_glob]
        )
        oof_probs["arm3_s2_clay_zeroshot"][val_loc] = p3_val
        oof_raw["arm3_s2_clay_zeroshot"][val_loc] = ft.clay_s2_cos_dist[val_glob]
        fold_thrs["arm3_s2_clay_zeroshot"].append(_optimal_f1_threshold(y_tr, p3_tr))
        if len(unlabeled_idx):
            unlab_probs_accum["arm3_s2_clay_zeroshot"] += _platt_calibrate_1d(
                ft.clay_s2_cos_dist[tr_glob], y_tr, ft.clay_s2_cos_dist[unlabeled_idx]
            )

        # --- Arm 4: Zero-Shot 0.6m NAIP Clay v1.5 (roof-core tokens if available, else CLS) ---
        naip_zs = (
            ft.clay_naip_roof_cos_dist
            if ft.clay_naip_roof_cos_dist is not None
            else ft.clay_naip_cos_dist
        )
        p4_tr = _platt_calibrate_1d(naip_zs[tr_glob], y_tr, naip_zs[tr_glob])
        p4_val = _platt_calibrate_1d(naip_zs[tr_glob], y_tr, naip_zs[val_glob])
        oof_probs["arm4_naip_clay_zeroshot"][val_loc] = p4_val
        oof_raw["arm4_naip_clay_zeroshot"][val_loc] = naip_zs[val_glob]
        fold_thrs["arm4_naip_clay_zeroshot"].append(_optimal_f1_threshold(y_tr, p4_tr))
        if len(unlabeled_idx):
            unlab_probs_accum["arm4_naip_clay_zeroshot"] += _platt_calibrate_1d(
                naip_zs[tr_glob], y_tr, naip_zs[unlabeled_idx]
            )

        # --- Arm 5: Heuristic Lahaina Formula (0.65 Clay + 0.35 dNBR) ---
        p5_tr = _platt_calibrate_1d(lahaina_raw[tr_glob], y_tr, lahaina_raw[tr_glob])
        p5_val = _platt_calibrate_1d(lahaina_raw[tr_glob], y_tr, lahaina_raw[val_glob])
        oof_probs["arm5_heuristic_lahaina"][val_loc] = p5_val
        oof_raw["arm5_heuristic_lahaina"][val_loc] = lahaina_raw[val_glob]
        fold_thrs["arm5_heuristic_lahaina"].append(_optimal_f1_threshold(y_tr, p5_tr))
        if len(unlabeled_idx):
            unlab_probs_accum["arm5_heuristic_lahaina"] += _platt_calibrate_1d(
                lahaina_raw[tr_glob], y_tr, lahaina_raw[unlabeled_idx]
            )

        # --- Arm 6: Best-of-Breed Multi-Modal Fusion (fold-fit PCA + Scaler + Calibrated Stack) ---
        eval_combined = np.concatenate([val_glob, unlabeled_idx]) if len(unlabeled_idx) else val_glob
        x_tr, x_eval_all, modality_cols, _ = _build_fold_design_matrices(
            ft, tr_glob, eval_combined, naip_pca_k=naip_pca_k, s2_pca_k=s2_pca_k
        )
        x_val = x_eval_all[: len(val_glob)]
        x_unlab = x_eval_all[len(val_glob) :]

        # --- Arm 5b: Immediate-2020-Only Multi-Modal Control (ZERO 2022 post-fire NAIP features!) ---
        non_naip_cols = [
            col
            for mod_k, cols in modality_cols.items()
            if mod_k not in ("naip_06m_clay", "naip_06m_radiometrics")
            for col in cols
        ]
        p5b_val, _, _, _, _, opt_thr5b, gbdt5b, log5b, meta5b = _nested_calibrated_stack_fold(
            x_tr[:, non_naip_cols],
            y_tr,
            ft.block_ids[tr_glob],
            x_val[:, non_naip_cols],
            seed=seed + fold_id * 11,
            use_sklearn=sklearn_active,
        )
        oof_probs["arm5b_immediate_2020_only"][val_loc] = p5b_val
        oof_raw["arm5b_immediate_2020_only"][val_loc] = p5b_val
        fold_thrs["arm5b_immediate_2020_only"].append(opt_thr5b)
        if len(unlabeled_idx):
            def _lg5b(p: np.ndarray) -> np.ndarray:
                pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                return np.log(pc / (1.0 - pc))

            unlab_probs_accum["arm5b_immediate_2020_only"] += meta5b.predict_proba(
                np.column_stack(
                    [
                        _lg5b(_predict_pos_prob(gbdt5b, x_unlab[:, non_naip_cols])),
                        _lg5b(_predict_pos_prob(log5b, x_unlab[:, non_naip_cols])),
                    ]
                )
            )

        (
            p6_val,
            p6_gbdt_val,
            p6_log_val,
            oof6_tr,
            q_hat,
            opt_thr6,
            gbdt_m,
            log_m,
            meta_m,
        ) = _nested_calibrated_stack_fold(
            x_tr,
            y_tr,
            ft.block_ids[tr_glob],
            x_val,
            seed=seed + fold_id * 13,
            use_sklearn=sklearn_active,
        )
        oof_probs["arm6_multimodal_fusion"][val_loc] = p6_val
        oof_raw["arm6_multimodal_fusion"][val_loc] = p6_val
        oof_arm6_gbdt[val_loc] = p6_gbdt_val
        oof_arm6_log[val_loc] = p6_log_val
        fold_thrs["arm6_multimodal_fusion"].append(opt_thr6)
        unlab_qhat_list.append(q_hat)

        # Mondrian Spatial-CV Split Conformal (`alpha=0.10`, per-stratum calibration inside train fold!)
        nonconf_tr = np.where(y_tr == 1, 1.0 - oof6_tr, oof6_tr)
        stratum_tr = canopy_all[tr_glob]
        q_by_stratum: dict[str, float] = {}
        for st_name in ("closed_redwood_canopy", "open_moderate_wui"):
            sm_tr = stratum_tr == st_name
            n_st = int(np.sum(sm_tr))
            if n_st >= 15:
                ql = min(1.0, math.ceil((n_st + 1) * 0.90) / float(n_st))
                qs = float(np.quantile(nonconf_tr[sm_tr], ql))
            else:
                qs = q_hat
            q_by_stratum[st_name] = qs
            mondrian_qhat_lists[st_name].append(qs)

        for j_i, pj in enumerate(p6_val):
            st_v = str(canopy_all[val_glob[j_i]])
            q_use = q_by_stratum.get(st_v, q_hat)
            inc_pos = (1.0 - pj) <= q_use
            inc_neg = pj <= q_use
            if inc_pos and not inc_neg:
                cset = "destroyed"
            elif inc_neg and not inc_pos:
                cset = "intact"
            else:
                cset = "uncertain_review"
            conformal_sets_lab[val_loc[j_i]] = cset

        if len(unlabeled_idx):
            def _lg(p: np.ndarray) -> np.ndarray:
                pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                return np.log(pc / (1.0 - pc))

            unlab_probs_accum["arm6_multimodal_fusion"] += meta_m.predict_proba(
                np.column_stack(
                    [_lg(_predict_pos_prob(gbdt_m, x_unlab)), _lg(_predict_pos_prob(log_m, x_unlab))]
                )
            )

        # --- Optional Arm 7: Multi-FM Ensemble (Clay v1.5 + DOFA-Large + S2 + SAR + 3DEP/LiDAR) ---
        if has_dofa:
            x7_tr, x7_eval_all, _, _ = _build_fold_design_matrices(
                ft,
                tr_glob,
                eval_combined,
                naip_pca_k=naip_pca_k,
                s2_pca_k=s2_pca_k,
                include_dofa=True,
                dofa_pca_k=16,
            )
            x7_val = x7_eval_all[: len(val_glob)]
            x7_unlab = x7_eval_all[len(val_glob) :]
            p7_val, _, _, _, _, opt_thr7, gbdt7, log7, meta7 = _nested_calibrated_stack_fold(
                x7_tr,
                y_tr,
                ft.block_ids[tr_glob],
                x7_val,
                seed=seed + fold_id * 17,
                use_sklearn=sklearn_active,
            )
            oof_probs["arm7_multifm_clay_dofa"][val_loc] = p7_val
            oof_raw["arm7_multifm_clay_dofa"][val_loc] = p7_val
            fold_thrs["arm7_multifm_clay_dofa"].append(opt_thr7)
            if len(unlabeled_idx):
                def _lg7(p: np.ndarray) -> np.ndarray:
                    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                    return np.log(pc / (1.0 - pc))

                unlab_probs_accum["arm7_multifm_clay_dofa"] += meta7.predict_proba(
                    np.column_stack(
                        [
                            _lg7(_predict_pos_prob(gbdt7, x7_unlab)),
                            _lg7(_predict_pos_prob(log7, x7_unlab)),
                        ]
                    )
                )

        # Modality-grouped permutation importance strictly on held-out validation fold
        base_fold_auc = compute_roc_auc(y_val, p6_val)

        def _predict_stack(x_mat: np.ndarray) -> np.ndarray:
            pg = np.clip(_predict_pos_prob(gbdt_m, x_mat), 1e-4, 1.0 - 1e-4)
            pl = np.clip(_predict_pos_prob(log_m, x_mat), 1e-4, 1.0 - 1e-4)
            return meta_m.predict_proba(
                np.column_stack([np.log(pg / (1.0 - pg)), np.log(pl / (1.0 - pl))])
            )

        for mod_name, cols in modality_cols.items():
            drops = []
            for _ in range(5):
                x_perm = x_val.copy()
                perm_idx = perm_rng.permutation(len(x_val))
                x_perm[:, cols] = x_perm[perm_idx][:, cols]
                drops.append(base_fold_auc - compute_roc_auc(y_val, _predict_stack(x_perm)))
            perm_drops_by_mod.setdefault(mod_name, []).append(float(np.mean(drops)))

    # Aggregate thresholds (median of training-fold thresholds — never tuned on OOF!)
    arm_thresholds = {k: float(np.median(fold_thrs[k])) for k in arm_keys}

    # Build full-length N probability arrays (held-out OOF for labeled; 5-fold ensemble mean for unlabeled)
    n_f = float(len(unique_folds))
    arm_probs_all: dict[str, np.ndarray] = {}
    for k in arm_keys:
        arr = np.zeros(n_all, dtype=np.float32)
        arr[labeled_idx] = oof_probs[k].astype(np.float32)
        if len(unlabeled_idx):
            arr[unlabeled_idx] = (unlab_probs_accum[k] / n_f).astype(np.float32)
        arm_probs_all[k] = arr

    conformal_set_all = np.full(n_all, "uncertain_review", dtype=object)
    conformal_set_all[labeled_idx] = conformal_sets_lab
    if len(unlabeled_idx):
        med_q = float(np.median(unlab_qhat_list))
        for ui in unlabeled_idx:
            pj = float(arm_probs_all["arm6_multimodal_fusion"][ui])
            inc_pos = (1.0 - pj) <= med_q
            inc_neg = pj <= med_q
            if inc_pos and not inc_neg:
                conformal_set_all[ui] = "destroyed"
            elif inc_neg and not inc_pos:
                conformal_set_all[ui] = "intact"

    # Compute exact metrics + 1,000-iter paired spatial-block bootstrap vs. Arm 1 (dNBR)
    arms_report: dict[str, Any] = {}
    for k in arm_keys:
        m = compute_binary_metrics(
            y_lab,
            oof_probs[k],
            threshold=arm_thresholds[k],
            raw_scores=oof_raw[k],
        )
        boot = paired_block_bootstrap(
            y_lab,
            oof_probs[k],
            oof_probs["arm1_s2_dnbr"],
            blocks_lab,
            thr_arm=arm_thresholds[k],
            thr_base=arm_thresholds["arm1_s2_dnbr"],
            scores_arm=oof_raw[k],
            scores_base=oof_raw["arm1_s2_dnbr"],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        m["label"] = arm_labels[k]
        m["bootstrap"] = boot
        m["delong_vs_dnbr"] = fast_delong_auc_test(
            y_lab, oof_raw[k], oof_raw["arm1_s2_dnbr"]
        )
        arms_report[k] = m

    # Arm 6 sub-model calibration breakdown (HistGBDT vs. L2 Logistic vs. Calibrated Stack)
    arm6_ece, arm6_rel_bins = compute_ece(y_lab, oof_probs["arm6_multimodal_fusion"], n_bins=10)
    arm6_submodels = {
        "hist_gbdt_calibrated": compute_binary_metrics(
            y_lab, oof_arm6_gbdt, threshold=arm_thresholds["arm6_multimodal_fusion"]
        ),
        "logistic_l2_calibrated": compute_binary_metrics(
            y_lab, oof_arm6_log, threshold=arm_thresholds["arm6_multimodal_fusion"]
        ),
        "stacked_calibrated": arms_report["arm6_multimodal_fusion"],
        "reliability_bins": arm6_rel_bins,
        "ece": round(float(arm6_ece), 4),
    }

    # Mondrian Split-Conformal Prediction summary (90% target coverage overall & per canopy stratum)
    covered = np.array(
        [
            (cs == "uncertain_review")
            or (cs == "destroyed" and yi == 1)
            or (cs == "intact" and yi == 0)
            for cs, yi in zip(conformal_sets_lab, y_lab)
        ],
        dtype=bool,
    )
    singleton = conformal_sets_lab != "uncertain_review"
    singleton_acc = float(np.mean(covered[singleton])) if np.any(singleton) else 0.0
    conformal_by_stratum: dict[str, Any] = {}
    for st_name in ("closed_redwood_canopy", "open_moderate_wui"):
        sm = canopy_lab == st_name
        if not np.any(sm):
            continue
        st_sing = singleton[sm]
        conformal_by_stratum[st_name] = {
            "n": int(np.sum(sm)),
            "empirical_coverage": round(float(np.mean(covered[sm])), 4),
            "singleton_rate": round(float(np.mean(st_sing)), 4),
            "uncertain_review_rate": round(float(np.mean(~st_sing)), 4),
            "median_q_hat": round(float(np.median(mondrian_qhat_lists[st_name])), 4),
        }
    conformal_summary = {
        "method": "mondrian_spatial_cv_split_conformal",
        "target_coverage": 0.90,
        "empirical_coverage": round(float(np.mean(covered)), 4),
        "singleton_rate": round(float(np.mean(singleton)), 4),
        "singleton_accuracy": round(float(singleton_acc), 4),
        "uncertain_review_rate": round(float(np.mean(~singleton)), 4),
        "uncertain_review_count": int(np.sum(~singleton)),
        "median_q_hat": round(float(np.median(unlab_qhat_list)), 4),
        "by_canopy_stratum": conformal_by_stratum,
    }

    # Multi-Task Ordinal CAL FIRE DINS Head (5-class Frank-Hall QWK & Ordinal MAE)
    ordinal_dins = _run_ordinal_dins_head(
        ft,
        seed=seed,
        naip_pca_k=naip_pca_k,
        s2_pca_k=s2_pca_k,
        use_sklearn=sklearn_active,
    )

    # Canopy-stratified metrics (Closed Coastal Redwood Canopy vs. Open/Moderate WUI)
    stratified: dict[str, Any] = {}
    for stratum in ("closed_redwood_canopy", "open_moderate_wui"):
        sm = canopy_lab == stratum
        if not np.any(sm):
            continue
        stratified[stratum] = {
            "n": int(np.sum(sm)),
            "destroyed_rate": round(float(np.mean(y_lab[sm] == 1)), 4),
            "arm1_s2_dnbr": compute_binary_metrics(
                y_lab[sm],
                oof_probs["arm1_s2_dnbr"][sm],
                threshold=arm_thresholds["arm1_s2_dnbr"],
                raw_scores=oof_raw["arm1_s2_dnbr"][sm],
            ),
            "arm4_naip_clay_zeroshot": compute_binary_metrics(
                y_lab[sm],
                oof_probs["arm4_naip_clay_zeroshot"][sm],
                threshold=arm_thresholds["arm4_naip_clay_zeroshot"],
                raw_scores=oof_raw["arm4_naip_clay_zeroshot"][sm],
            ),
            "arm5b_immediate_2020_only": compute_binary_metrics(
                y_lab[sm],
                oof_probs["arm5b_immediate_2020_only"][sm],
                threshold=arm_thresholds["arm5b_immediate_2020_only"],
            ),
            "arm6_multimodal_fusion": compute_binary_metrics(
                y_lab[sm],
                oof_probs["arm6_multimodal_fusion"][sm],
                threshold=arm_thresholds["arm6_multimodal_fusion"],
            ),
        }

    # Modality-grouped permutation feature importance
    raw_imp = {m: max(0.0, float(np.mean(v))) for m, v in perm_drops_by_mod.items()}
    imp_sum = sum(raw_imp.values()) or 1.0
    modality_importance = {
        m: {
            "mean_auc_drop": round(float(np.mean(v)), 5),
            "normalized_share": round(raw_imp[m] / imp_sum, 4),
        }
        for m, v in sorted(perm_drops_by_mod.items(), key=lambda kv: -float(np.mean(kv[1])))
    }

    # Spatial residual Moran's I diagnostic on Arm 1 (dNBR) vs. Arm 6 (Fusion) held-out residuals
    residuals_arm1 = y_lab.astype(np.float64) - oof_probs["arm1_s2_dnbr"]
    residuals_arm6 = y_lab.astype(np.float64) - oof_probs["arm6_multimodal_fusion"]
    morans_i_arm1 = compute_morans_i_knn(
        ft.xs_utm[labeled_idx], ft.ys_utm[labeled_idx], residuals_arm1, k=8
    )
    morans_i = compute_morans_i_knn(
        ft.xs_utm[labeled_idx], ft.ys_utm[labeled_idx], residuals_arm6, k=8
    )

    # Top-10 honest FP & Top-10 honest FN failure cases with coordinates & root cause
    p6_lab = oof_probs["arm6_multimodal_fusion"]
    thr6 = arm_thresholds["arm6_multimodal_fusion"]
    fp_loc = np.flatnonzero((p6_lab >= thr6) & (y_lab == 0))
    fn_loc = np.flatnonzero((p6_lab < thr6) & (y_lab == 1))
    fp_top = fp_loc[np.argsort(-p6_lab[fp_loc])[:10]]
    fn_top = fn_loc[np.argsort(p6_lab[fn_loc])[:10]]

    def _format_failure(loc_idx: int, *, is_fp: bool) -> dict[str, Any]:
        gi = int(labeled_idx[loc_idx])
        return {
            "structure_id": str(ft.structure_ids[gi]),
            "lon": round(float(ft.lons[gi]), 6),
            "lat": round(float(ft.lats[gi]), 6),
            "block_id": str(ft.block_ids[gi]),
            "spatial_fold": int(ft.spatial_folds[gi]),
            "label_destroyed": int(ft.label_destroyed[gi]),
            "damage_raw": str(ft.damage_raw[gi]),
            "fused_prob": round(float(p6_lab[loc_idx]), 4),
            "clay_naip_cos_dist": round(float(ft.clay_naip_cos_dist[gi]), 4),
            "clay_s2_cos_dist": round(float(ft.clay_s2_cos_dist[gi]), 4),
            "dnbr": round(float(ft.dnbr[gi]), 4),
            "dvh_db": round(float(ft.dvh_db[gi]), 4),
            "pre_ndvi": round(float(ft.pre_ndvi[gi]), 4),
            "slope_deg": round(float(ft.slope_deg[gi]), 2),
            "canopy_stratum": str(canopy_all[gi]),
            "probable_root_cause": _tag_failure_root_cause(
                is_fp=is_fp,
                pre_ndvi=float(ft.pre_ndvi[gi]),
                clay_naip_cos=float(ft.clay_naip_cos_dist[gi]),
                dnbr=float(ft.dnbr[gi]),
                dvh_db=float(ft.dvh_db[gi]),
                slope_deg=float(ft.slope_deg[gi]),
                naip_valid=bool(ft.naip_valid[gi]),
            ),
        }

    failure_cases = {
        "top_false_positives": [_format_failure(int(i), is_fp=True) for i in fp_top],
        "top_false_negatives": [_format_failure(int(i), is_fp=False) for i in fn_top],
    }

    # Continuous spectral baseline check: dNBR vs RdNBR vs RBR (proves Arm 1 isn't a weak spectral baseline)
    spectral_baselines = {
        "dnbr": {
            "roc_auc": round(compute_roc_auc(y_lab, ft.dnbr[labeled_idx]), 4),
            "pr_auc": round(compute_pr_auc(y_lab, ft.dnbr[labeled_idx]), 4),
        },
        "rdnbr": {
            "roc_auc": round(compute_roc_auc(y_lab, ft.rdnbr[labeled_idx]), 4),
            "pr_auc": round(compute_pr_auc(y_lab, ft.rdnbr[labeled_idx]), 4),
            "delong_vs_dnbr": fast_delong_auc_test(y_lab, ft.rdnbr[labeled_idx], ft.dnbr[labeled_idx]),
        },
        "rbr": {
            "roc_auc": round(compute_roc_auc(y_lab, ft.rbr[labeled_idx]), 4),
            "pr_auc": round(compute_pr_auc(y_lab, ft.rbr[labeled_idx]), 4),
            "delong_vs_dnbr": fast_delong_auc_test(y_lab, ft.rbr[labeled_idx], ft.dnbr[labeled_idx]),
        },
    }

    scorecard = {
        "protocol": {
            "seed": int(seed),
            "cv_strategy": "1km_utm_spatial_block_stratified_kfold",
            "n_folds": len(unique_folds),
            "n_spatial_blocks_labeled": len(set(str(b) for b in blocks_lab)),
            "pca_fit_inside_training_fold_only": True,
            "naip_pca_components": int(naip_pca_k),
            "s2_pca_components": int(s2_pca_k),
            "model_backend": model_backend,
            "n_total_structures": int(n_all),
            "n_labeled_binary": int(len(labeled_idx)),
            "n_destroyed": int(np.sum(y_lab == 1)),
            "n_no_damage": int(np.sum(y_lab == 0)),
            "n_excluded_other_inaccessible": int(len(unlabeled_idx)),
        },
        "arm1_spectral_baselines": spectral_baselines,
        "arms": arms_report,
        "arm6_calibration_breakdown": arm6_submodels,
        "split_conformal_90pct": conformal_summary,
        "ordinal_dins_5class": ordinal_dins,
        "canopy_stratified": stratified,
        "modality_permutation_importance": modality_importance,
        "spatial_diagnostics": {
            "arm1_dnbr_residual_morans_i_k8": morans_i_arm1,
            "arm6_residual_morans_i_k8": morans_i,
            "morans_i_reduction_vs_dnbr": round(float(morans_i_arm1 - morans_i), 4),
            "spatial_blocks_strictly_disjoint": True,
        },
        "failure_cases": failure_cases,
    }

    return FusionEvaluationOutput(
        scorecard=scorecard,
        arm_probs_all=arm_probs_all,
        conformal_set_all=conformal_set_all,
        arm6_threshold=arm_thresholds["arm6_multimodal_fusion"],
        canopy_stratum_all=canopy_all,
    )
