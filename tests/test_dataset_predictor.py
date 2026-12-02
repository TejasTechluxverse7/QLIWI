"""Tests for dataset generation and PyTorch LSTM blockage predictor."""

import numpy as np

from qliwi.config import ExperimentConfig, MobilityConfig, PredictorConfig
from qliwi.dataset import DatasetBundle, extract_pair_sequences, generate_dataset
from qliwi.predictor import (
    BlockagePredictor,
    LogisticBlockagePredictor,
    PersistencePredictor,
    compute_classification_metrics,
    split_episodes_train_val_test,
    train_blockage_predictor,
)


def test_dataset_generation_and_roundtrip(tmp_path):
    cfg = ExperimentConfig(
        mobility=MobilityConfig(num_users=4, num_steps=20),
    )
    save_file = tmp_path / "ds.npz"
    bundle = generate_dataset(cfg, num_episodes=3, base_seed=77, save_path=save_file)
    assert save_file.exists()
    assert save_file.with_suffix(".meta.json").exists()

    loaded = DatasetBundle.load(save_file)
    assert np.allclose(loaded.positions, bundle.positions)
    assert np.array_equal(loaded.blockage_events, bundle.blockage_events)
    assert np.array_equal(loaded.associations, bundle.associations)
    assert loaded.positions.shape == (3, 20, 4, 2)

    X, y, ep_ids = extract_pair_sequences(loaded, window_k=4)
    assert X.shape == (3 * 16 * 4 * 5, 4, 19)
    assert y.shape == (3 * 16 * 4 * 5,)
    assert set(np.unique(ep_ids).tolist()) == {0, 1, 2}


def test_lstm_training_checkpoint_and_metrics(tmp_path):
    ckpt = tmp_path / "lstm.pt"
    cfg = ExperimentConfig(
        mobility=MobilityConfig(num_users=4, num_steps=28),
        predictor=PredictorConfig(window_k=5, epochs=4, batch_size=64, checkpoint_path=str(ckpt)),
    )
    bundle = generate_dataset(cfg, num_episodes=5, base_seed=10)
    predictor, history, metrics = train_blockage_predictor(bundle, cfg.predictor, seed=42)

    assert ckpt.exists()
    assert len(history["train_loss"]) == 4
    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.brier_score <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0
    # Temporal persistence should allow non-trivial AUC (> 0.6) even after 4 quick epochs
    assert metrics.roc_auc > 0.60

    reloaded = BlockagePredictor.load(ckpt)
    X, _, _ = extract_pair_sequences(bundle, window_k=5)
    p1 = predictor.predict_probs(X[:32])
    p2 = reloaded.predict_probs(X[:32])
    assert np.allclose(p1, p2, atol=1e-5)


def test_episode_split_persistence_and_logreg():
    cfg = ExperimentConfig(
        mobility=MobilityConfig(num_users=4, num_steps=20),
        predictor=PredictorConfig(window_k=4, val_fraction=0.2, test_fraction=0.2),
    )
    bundle = generate_dataset(cfg, num_episodes=10, base_seed=50)
    sp = split_episodes_train_val_test(bundle, window_k=4, val_fraction=0.2, test_fraction=0.2)
    assert sp["train_episodes"] == 6
    assert sp["val_episodes"] == 2
    assert sp["test_episodes"] == 2

    lr = LogisticBlockagePredictor(window_k=4).fit(sp["X_train"], sp["y_train"])
    pers = PersistencePredictor(window_k=4)
    m_lr = compute_classification_metrics(sp["y_test"], lr.predict_probs(sp["X_test"]))
    m_per = compute_classification_metrics(sp["y_test"], pers.predict_probs(sp["X_test"]))
    assert m_lr.roc_auc > 0.70
    assert m_per.accuracy > 0.65
