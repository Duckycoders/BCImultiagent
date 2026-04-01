"""BCI-MACA experiment runner.

Provides a command-line interface for running BCI experiments using the
Multi-Agent Collaborative Architecture pipeline. Supports training,
testing, and full (train+test) modes with YAML configuration.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_config, get_default_config, SystemConfig
from src.core.pipeline import BCIMACAPipeline
from src.utils.metrics import (
    compute_accuracy,
    compute_kappa,
    compute_itr,
    compute_f1,
)


def setup_logging(log_level: str = "INFO") -> None:
    """Configure root logging with console and file handlers.

    Args:
        log_level: Logging level string (DEBUG, INFO, WARNING, ERROR).
    """
    log_path = Path("logs")
    log_path.mkdir(exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path / "experiment.log"),
        ],
    )


def load_data(
    data_dir: str,
    subject: Optional[str] = None,
    n_channels: int = 22,
    sfreq: float = 250.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load EEG experiment data from disk or generate synthetic data.

    Attempts to load real data from the specified directory. If the directory
    does not exist or contains no loadable files, generates synthetic EEG data
    for demonstration and testing purposes.

    Args:
        data_dir: Path to the data directory.
        subject: Optional subject identifier (e.g., 'A01').
        n_channels: Number of EEG channels.
        sfreq: Sampling frequency in Hz.

    Returns:
        Tuple of (data, labels) where data has shape
        (n_trials, n_channels, n_samples) and labels has shape (n_trials,).
    """
    logger = logging.getLogger(__name__)
    data_path = Path(data_dir)

    # Try to load real .npy data if available
    if data_path.exists():
        subject_suffix = f"_{subject}" if subject else ""
        data_file = data_path / f"data{subject_suffix}.npy"
        labels_file = data_path / f"labels{subject_suffix}.npy"

        if data_file.exists() and labels_file.exists():
            data = np.load(str(data_file))
            labels = np.load(str(labels_file))
            logger.info(
                f"Loaded real data: shape={data.shape}, labels={labels.shape}"
            )
            return data, labels

        # Try loading .gdf files via MNE
        gdf_files = list(data_path.glob(f"*{subject_suffix}*.gdf"))
        if gdf_files:
            try:
                import mne

                raw = mne.io.read_raw_gdf(str(gdf_files[0]), preload=True)
                events, event_id = mne.events_from_annotations(raw)
                epochs = mne.Epochs(
                    raw, events, event_id, tmin=0, tmax=4.0,
                    baseline=None, preload=True
                )
                data = epochs.get_data()
                labels = epochs.events[:, -1]
                logger.info(
                    f"Loaded GDF data: shape={data.shape}, labels={labels.shape}"
                )
                return data, labels
            except Exception as exc:
                logger.warning(f"Failed to load GDF file: {exc}")

    # Generate synthetic data for demonstration
    logger.info(
        "No real data found, generating synthetic EEG data for demonstration"
    )
    n_trials = 120
    n_samples = int(sfreq * 4)  # 4-second trials
    n_classes = 4

    rng = np.random.RandomState(42)
    data = np.zeros((n_trials, n_channels, n_samples))
    labels = np.zeros(n_trials, dtype=int)

    trials_per_class = n_trials // n_classes
    for class_idx in range(n_classes):
        start = class_idx * trials_per_class
        end = start + trials_per_class
        labels[start:end] = class_idx

        # Generate class-specific patterns in different frequency bands
        time_axis = np.arange(n_samples) / sfreq
        base_freq = 8 + class_idx * 3  # 8, 11, 14, 17 Hz

        for trial_idx in range(start, end):
            noise = rng.randn(n_channels, n_samples) * 5.0
            for ch in range(n_channels):
                phase = rng.uniform(0, 2 * np.pi)
                amplitude = 2.0 + rng.uniform(-0.5, 0.5)
                class_signal = amplitude * np.sin(
                    2 * np.pi * base_freq * time_axis + phase
                )
                data[trial_idx, ch, :] = noise[ch] + class_signal

    # Shuffle trials
    shuffle_idx = rng.permutation(n_trials)
    data = data[shuffle_idx]
    labels = labels[shuffle_idx]

    logger.info(
        f"Generated synthetic data: shape={data.shape}, "
        f"labels={labels.shape}, classes={np.unique(labels)}"
    )
    return data, labels


def run_experiment(
    config: SystemConfig,
    data_dir: str,
    subject: Optional[str] = None,
    mode: str = "both",
) -> Dict[str, Any]:
    """Run a complete BCI experiment using the multi-agent pipeline.

    Args:
        config: System configuration object.
        data_dir: Path to the data directory.
        subject: Optional subject identifier.
        mode: Experiment mode — 'train', 'test', or 'both'.

    Returns:
        Dictionary containing experiment results.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Starting experiment in '{mode}' mode")

    # Load data
    data, labels = load_data(
        data_dir,
        subject,
        n_channels=config.data.n_channels,
        sfreq=config.data.sampling_rate,
    )

    # Split into train/test sets (80/20)
    n_samples = len(data)
    n_train = int(0.8 * n_samples)

    train_data, train_labels = data[:n_train], labels[:n_train]
    test_data, test_labels = data[n_train:], labels[n_train:]

    logger.info(
        f"Data split: train={len(train_data)}, test={len(test_data)}"
    )

    # Initialize pipeline
    pipeline = BCIMACAPipeline()
    pipeline.initialize(config)

    results: Dict[str, Any] = {"config": {"mode": mode, "subject": subject}}

    # Training phase
    if mode in ("train", "both"):
        logger.info("=== Training Phase ===")
        train_result = pipeline.train(train_data, train_labels)
        results["train"] = train_result
        logger.info(
            f"Training accuracy: {train_result.get('train_accuracy', 'N/A')}"
        )

    # Testing phase
    if mode in ("test", "both"):
        logger.info("=== Testing Phase ===")

        # If test-only mode, still need to train first
        if mode == "test":
            logger.info("Test-only mode: training first...")
            pipeline.train(train_data, train_labels)

        # Run full multi-agent pipeline on test data
        test_output = pipeline.run_offline(test_data, test_labels)

        predictions = np.array(test_output["predictions"])
        confidences = np.array(test_output["confidences"]) if test_output["confidences"] else np.array([])

        # Compute evaluation metrics
        n_classes = len(np.unique(labels))
        trial_duration = config.data.epoch_tmax - config.data.epoch_tmin
        accuracy = compute_accuracy(test_labels, predictions)
        kappa = compute_kappa(test_labels, predictions)
        itr = compute_itr(n_classes, accuracy, trial_duration)
        f1 = compute_f1(test_labels, predictions, average="macro")

        test_results = {
            "accuracy": float(accuracy),
            "kappa": float(kappa),
            "itr_bits_per_min": float(itr),
            "f1_macro": float(f1),
            "n_trials": len(test_data),
            "n_classes": n_classes,
            "mean_confidence": float(np.mean(confidences)) if len(confidences) > 0 else 0.0,
            "cognitive_states": test_output.get("cognitive_states", []),
        }
        results["test"] = test_results

        logger.info(
            f"Test results: Accuracy={accuracy:.3f}, Kappa={kappa:.3f}, "
            f"ITR={itr:.2f} bits/min, F1={f1:.3f}"
        )

    # Shutdown pipeline
    pipeline.shutdown()
    logger.info("Experiment completed successfully")
    return results


def main() -> None:
    """Entry point for the BCI-MACA experiment runner."""
    parser = argparse.ArgumentParser(
        description="BCI-MACA: Multi-Agent Collaborative Architecture Experiment Runner"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Directory containing EEG data",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Subject identifier (e.g., A01)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["train", "test", "both"],
        help="Experiment mode: train, test, or both",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/experiment_results.json",
        help="Path to save experiment results",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
        logger.info(f"Loaded configuration from {config_path}")
    else:
        logger.warning(
            f"Config file {config_path} not found, using default configuration"
        )
        config = get_default_config()

    # Run experiment
    try:
        results = run_experiment(config, args.data_dir, args.subject, args.mode)

        # Print results summary
        print("\n" + "=" * 60)
        print("  BCI-MACA EXPERIMENT RESULTS")
        print("=" * 60)

        if "train" in results:
            print("\n  Training Results:")
            train_acc = results["train"].get("train_accuracy", "N/A")
            if isinstance(train_acc, float):
                print(f"    Accuracy:  {train_acc:.4f}")
            else:
                print(f"    Accuracy:  {train_acc}")
            print(f"    Classes:   {results['train'].get('n_classes', 'N/A')}")

        if "test" in results:
            test = results["test"]
            print("\n  Test Results:")
            print(f"    Accuracy:    {test['accuracy']:.4f}")
            print(f"    Kappa:       {test['kappa']:.4f}")
            print(f"    F1 (macro):  {test['f1_macro']:.4f}")
            print(f"    ITR:         {test['itr_bits_per_min']:.2f} bits/min")
            print(f"    Confidence:  {test['mean_confidence']:.4f}")
            print(f"    Trials:      {test['n_trials']}")
            print(f"    Classes:     {test['n_classes']}")

        print("\n" + "=" * 60)

        # Save results to file
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Remove non-serializable cognitive_states for JSON output
        serializable_results = _make_serializable(results)
        with open(output_path, "w") as output_file:
            json.dump(serializable_results, output_file, indent=2)
        logger.info(f"Results saved to {output_path}")

    except Exception as exc:
        logger.error(f"Experiment failed: {exc}", exc_info=True)
        sys.exit(1)


def _make_serializable(obj: Any) -> Any:
    """Recursively convert non-serializable objects for JSON output.

    Args:
        obj: Object to convert.

    Returns:
        JSON-serializable version of the object.
    """
    if isinstance(obj, dict):
        return {key: _make_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


if __name__ == "__main__":
    main()