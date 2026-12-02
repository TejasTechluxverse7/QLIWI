"""Command-line entry point for QLIWI research workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig, MobilityConfig, PredictorConfig
from .dataset import generate_dataset
from .experiments import run_all_experiments
from .predictor import train_blockage_predictor
from .presentation import run_presentation_suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QLIWI: Hybrid Classical-Quantum LiFi/WiFi Optimization Framework"
    )
    parser.add_argument(
        "--mode",
        choices=("quick", "full", "presentation", "dataset", "train-lstm"),
        default="quick",
        help="Execution mode: quick smoke experiment, full 20-seed IEEE suite, presentation suite, dataset only, or LSTM only.",
    )
    parser.add_argument("--output-dir", default="artifacts", help="Directory for data, results, and plots.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of random seeds in full/presentation mode.")
    parser.add_argument("--steps", type=int, default=25, help="Time slots per episode.")
    parser.add_argument("--epochs", type=int, default=16, help="LSTM training epochs.")
    parser.add_argument("--rl-episodes", type=int, default=120, help="RL training episodes (PPO/DQN).")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "dataset":
        cfg = ExperimentConfig(mobility=MobilityConfig(num_users=8, num_steps=args.steps))
        ds_path = out / "data" / "qliwi_dataset.npz"
        bundle = generate_dataset(cfg, num_episodes=15, base_seed=2000, save_path=ds_path)
        print(f"Saved dataset to {ds_path} with shape {bundle.positions.shape}")
        return

    if args.mode == "train-lstm":
        cfg = ExperimentConfig(
            mobility=MobilityConfig(num_users=8, num_steps=args.steps),
            predictor=PredictorConfig(
                epochs=args.epochs, checkpoint_path=str(out / "checkpoints" / "lstm_blockage.pt")
            ),
        )
        bundle = generate_dataset(cfg, num_episodes=15, base_seed=2000, save_path=out / "data" / "qliwi_dataset.npz")
        _, _, metrics = train_blockage_predictor(bundle, cfg.predictor, seed=42, save_checkpoint=True)
        print("LSTM validation metrics:", json.dumps(metrics.__dict__, indent=2))
        return

    if args.mode == "presentation":
        pres_dir = out / "presentation" if out.name != "presentation" else out
        summary = run_presentation_suite(
            output_dir=pres_dir,
            num_seeds=max(20, args.seeds),
            num_steps=args.steps,
            lstm_epochs=args.epochs,
            rl_episodes=args.rl_episodes,
        )
        (pres_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Presentation suite complete. Outputs saved to {pres_dir}")
        return

    if args.mode == "quick":
        summary = run_all_experiments(
            output_dir=out,
            num_seeds=3,
            num_steps=20,
            lstm_epochs=5,
            rl_episodes=16,
            qaoa_steps=5,
        )
    else:
        summary = run_all_experiments(
            output_dir=out,
            num_seeds=max(20, args.seeds),
            num_steps=args.steps,
            lstm_epochs=args.epochs,
            rl_episodes=args.rl_episodes,
            qaoa_steps=3,
        )

    summary_path = out / "results" / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Experiments complete. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
