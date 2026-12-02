"""Blockage predictors (PyTorch LSTM, Logistic Regression, Persistence) and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import PredictorConfig
from .dataset import DatasetBundle, FEATURE_DIM, extract_pair_sequences

# Feature index of past observed blockage B_{t-1, u, a} in dataset.build_step_pair_features
BLOCKAGE_EVENT_FEAT_IDX = 15


class BlockageLSTM(nn.Module):
    """Sequence-to-one LSTM estimating P(blockage_t = 1 | history_{t-k:t-1})."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_h = self.norm(out[:, -1, :])
        return self.head(last_h).squeeze(-1)


@dataclass
class EvaluationMetrics:
    """Classification and calibration metrics for blockage prediction."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier_score: float


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> EvaluationMetrics:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and Brier score."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true_int, y_pred))
    prec = float(precision_score(y_true_int, y_pred, zero_division=0))
    rec = float(recall_score(y_true_int, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_int, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true_int, y_prob))
    auc = float(roc_auc_score(y_true_int, y_prob)) if len(np.unique(y_true_int)) > 1 else 0.5

    return EvaluationMetrics(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=auc,
        brier_score=brier,
    )


def compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute empirical fraction of positives vs mean predicted prob in each bin."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos, counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            mean_pred.append(float(np.mean(y_prob[mask])))
            frac_pos.append(float(np.mean(y_true[mask])))
            counts.append(int(np.sum(mask)))
    return np.asarray(mean_pred), np.asarray(frac_pos), np.asarray(counts)


class PersistencePredictor:
    """Baseline persistence predictor: next-slot blockage prob = current observed blockage."""

    def __init__(self, window_k: int = 8) -> None:
        self.window_k = int(window_k)

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.clip(X[:, -1, BLOCKAGE_EVENT_FEAT_IDX].astype(np.float32), 0.0, 1.0)

    def predict_pair_matrix(self, history_window: np.ndarray) -> np.ndarray:
        """Predict (U, A) matrix from (k, U, A, F) window using strictly t-1 blockage."""
        return np.clip(history_window[-1, :, :, BLOCKAGE_EVENT_FEAT_IDX].astype(float), 0.0, 0.99)


class LogisticBlockagePredictor:
    """Flattened k-slot window logistic regression baseline with StandardScaler."""

    def __init__(self, window_k: int = 8, c_reg: float = 1.0) -> None:
        self.window_k = int(window_k)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=500, C=c_reg, random_state=42)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LogisticBlockagePredictor":
        Xf = X_train.reshape(len(X_train), -1)
        Xf_s = self.scaler.fit_transform(Xf)
        self.clf.fit(Xf_s, y_train.astype(int))
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        Xf = X.reshape(len(X), -1)
        Xf_s = self.scaler.transform(Xf)
        return self.clf.predict_proba(Xf_s)[:, 1].astype(np.float32)

    def predict_pair_matrix(self, history_window: np.ndarray) -> np.ndarray:
        k, U, A, F = history_window.shape
        x_pairs = np.transpose(history_window, (1, 2, 0, 3)).reshape(U * A, k, F)
        p_flat = self.predict_probs(x_pairs)
        return np.clip(p_flat.reshape(U, A), 0.0, 0.99)


class BlockagePredictor:
    """Trained PyTorch LSTM inference wrapper with saved feature normalization."""

    def __init__(
        self,
        model: BlockageLSTM,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        window_k: int,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = np.where(feat_std < 1e-6, 1.0, feat_std).astype(np.float32)
        self.window_k = int(window_k)
        self.device = device

    def predict_probs(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Predict blockage probabilities in [0, 1] for (N, k, F) feature windows."""
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        x_norm = (X.astype(np.float32) - self.feat_mean) / self.feat_std
        probs = []
        with torch.no_grad():
            for start in range(0, len(x_norm), batch_size):
                xb = torch.from_numpy(x_norm[start : start + batch_size]).to(self.device)
                logits = self.model(xb)
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def predict_pair_matrix(self, history_window: np.ndarray) -> np.ndarray:
        """Predict (U, A) blockage matrix from (k, U, A, F) history window."""
        k, U, A, F = history_window.shape
        if k != self.window_k:
            raise ValueError(f"Expected window length {self.window_k}, got {k}")
        x_pairs = np.transpose(history_window, (1, 2, 0, 3)).reshape(U * A, k, F)
        p_flat = self.predict_probs(x_pairs)
        return np.clip(p_flat.reshape(U, A), 0.0, 0.99)

    def save(self, checkpoint_path: str | Path, metrics: Dict[str, float] | None = None) -> Path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "input_dim": int(self.feat_mean.shape[-1]),
                "hidden_size": int(self.model.lstm.hidden_size),
                "num_layers": int(self.model.lstm.num_layers),
                "dropout": float(self.model.lstm.dropout),
                "window_k": self.window_k,
                "feat_mean": self.feat_mean,
                "feat_std": self.feat_std,
                "metrics": metrics or {},
            },
            path,
        )
        return path

    @classmethod
    def load(cls, checkpoint_path: str | Path, device: str = "cpu") -> "BlockagePredictor":
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = BlockageLSTM(
            input_dim=int(ckpt["input_dim"]),
            hidden_size=int(ckpt["hidden_size"]),
            num_layers=int(ckpt["num_layers"]),
            dropout=float(ckpt["dropout"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        return cls(
            model=model,
            feat_mean=np.asarray(ckpt["feat_mean"], dtype=np.float32),
            feat_std=np.asarray(ckpt["feat_std"], dtype=np.float32),
            window_k=int(ckpt["window_k"]),
            device=device,
        )


def split_episodes_train_val_test(
    bundle: DatasetBundle,
    window_k: int,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> Dict[str, object]:
    """Perform leak-free episode-level train/validation/test split."""
    X, y, ep_ids = extract_pair_sequences(bundle, window_k)
    unique_eps = np.unique(ep_ids)
    n_ep = len(unique_eps)

    if n_ep < 3:
        n_val_ep = max(1, int(round(n_ep * val_fraction))) if n_ep > 1 else 0
        train_eps = unique_eps[: max(1, n_ep - n_val_ep)].tolist()
        val_eps = unique_eps[max(1, n_ep - n_val_ep) :].tolist() if n_val_ep > 0 else train_eps
        test_eps = val_eps
    else:
        n_test = max(1, int(round(n_ep * test_fraction)))
        n_val = max(1, int(round(n_ep * val_fraction)))
        if n_test + n_val >= n_ep:
            n_test = 1
            n_val = 1
        n_train = n_ep - n_val - n_test
        train_eps = unique_eps[:n_train].tolist()
        val_eps = unique_eps[n_train : n_train + n_val].tolist()
        test_eps = unique_eps[n_train + n_val :].tolist()

    tr_mask = np.isin(ep_ids, train_eps)
    va_mask = np.isin(ep_ids, val_eps)
    te_mask = np.isin(ep_ids, test_eps)
    return {
        "X_train": X[tr_mask],
        "y_train": y[tr_mask],
        "X_val": X[va_mask],
        "y_val": y[va_mask],
        "X_test": X[te_mask],
        "y_test": y[te_mask],
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "test_episodes": len(test_eps),
        "train_ep_ids": train_eps,
        "val_ep_ids": val_eps,
        "test_ep_ids": test_eps,
    }


def train_blockage_predictor(
    bundle: DatasetBundle,
    pred_cfg: PredictorConfig,
    seed: int = 42,
    save_checkpoint: bool = True,
    use_test_split: bool = False,
) -> Tuple[BlockagePredictor, Dict[str, list[float]], EvaluationMetrics]:
    """Train and validate BlockageLSTM on episode-split sliding windows."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if use_test_split:
        sp = split_episodes_train_val_test(
            bundle,
            pred_cfg.window_k,
            val_fraction=pred_cfg.val_fraction,
            test_fraction=pred_cfg.test_fraction,
        )
        X_train, y_train = sp["X_train"], sp["y_train"]
        X_val, y_val = sp["X_val"], sp["y_val"]
        X_eval, y_eval = sp["X_test"], sp["y_test"]
    else:
        X, y, ep_ids = extract_pair_sequences(bundle, pred_cfg.window_k)
        unique_eps = np.unique(ep_ids)
        n_val_eps = max(1, int(round(len(unique_eps) * pred_cfg.val_fraction)))
        if len(unique_eps) == 1:
            split_idx = int(len(X) * (1.0 - pred_cfg.val_fraction))
            train_mask = np.zeros(len(X), dtype=bool)
            train_mask[:split_idx] = True
            val_mask = ~train_mask
        else:
            val_eps = set(unique_eps[-n_val_eps:].tolist())
            val_mask = np.isin(ep_ids, list(val_eps))
            train_mask = ~val_mask
        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        X_eval, y_eval = X_val, y_val

    feat_mean = X_train.mean(axis=(0, 1), keepdims=True)
    feat_std = X_train.std(axis=(0, 1), keepdims=True)
    feat_std = np.where(feat_std < 1e-6, 1.0, feat_std)

    X_train_n = ((X_train - feat_mean) / feat_std).astype(np.float32)
    X_val_n = ((X_val - feat_mean) / feat_std).astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BlockageLSTM(
        input_dim=X_train.shape[-1],
        hidden_size=pred_cfg.hidden_size,
        num_layers=pred_cfg.num_layers,
        dropout=pred_cfg.dropout,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=pred_cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_n), torch.from_numpy(y_val.astype(np.float32))),
        batch_size=512,
        shuffle=False,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=pred_cfg.lr, weight_decay=pred_cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, pred_cfg.epochs)
    )

    history: Dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for _ in range(pred_cfg.epochs):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
            n_tr += len(xb)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += float(loss.item()) * len(xb)
                n_va += len(xb)

        tr_mean = tr_loss / max(1, n_tr)
        va_mean = va_loss / max(1, n_va)
        history["train_loss"].append(tr_mean)
        history["val_loss"].append(va_mean)

        if va_mean < best_val_loss:
            best_val_loss = va_mean
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    predictor = BlockagePredictor(
        model=model,
        feat_mean=feat_mean,
        feat_std=feat_std,
        window_k=pred_cfg.window_k,
        device=device,
    )
    eval_probs = predictor.predict_probs(X_eval)
    eval_metrics = compute_classification_metrics(y_eval, eval_probs)

    if save_checkpoint:
        predictor.save(pred_cfg.checkpoint_path, metrics=eval_metrics.__dict__)

    return predictor, history, eval_metrics
