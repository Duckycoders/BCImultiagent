"""Evaluation metrics for BCI Multi-Agent System.

This module provides various evaluation metrics for BCI classification
and multi-agent collaboration assessment.
"""

from typing import Optional

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        
    Returns:
        Accuracy score between 0.0 and 1.0.
        
    Raises:
        ValueError: If input arrays have different lengths.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    return float(accuracy_score(y_true, y_pred))


def compute_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Cohen's Kappa coefficient.
    
    Cohen's Kappa measures inter-rater agreement for qualitative items.
    It is generally thought to be a more robust measure than simple percent
    agreement calculation, as it takes into account the agreement occurring
    by chance.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        
    Returns:
        Kappa score between -1.0 and 1.0.
        
    Raises:
        ValueError: If input arrays have different lengths.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    return float(cohen_kappa_score(y_true, y_pred))


def compute_itr(
    n_classes: int,
    accuracy: float,
    trial_duration: float
) -> float:
    """Compute Information Transfer Rate (ITR).
    
    ITR is a standard metric for BCI systems that measures the amount of
    information transmitted per unit time, typically measured in bits/minute.
    
    Args:
        n_classes: Number of classes in the classification problem.
        accuracy: Classification accuracy (0.0 to 1.0).
        trial_duration: Duration of each trial in seconds.
        
    Returns:
        ITR in bits/minute.
        
    Raises:
        ValueError: If accuracy is not in [0, 1] or if parameters are invalid.
    """
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError("accuracy must be between 0.0 and 1.0")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if trial_duration <= 0:
        raise ValueError("trial_duration must be positive")
    
    if accuracy <= 1.0 / n_classes:
        return 0.0
    
    log2_n = np.log2(n_classes)
    log2_p = accuracy * np.log2(accuracy)
    log2_p_remainder = (1.0 - accuracy) * np.log2((1.0 - accuracy) / (n_classes - 1))
    
    bits_per_trial = log2_n + log2_p + log2_p_remainder
    
    itr_bits_per_second = bits_per_trial / trial_duration
    itr_bits_per_minute = itr_bits_per_second * 60
    
    return float(itr_bits_per_minute)


def compute_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "weighted"
) -> float:
    """Compute F1 score.
    
    The F1 score is the harmonic mean of precision and recall. It provides
    a better measure of the incorrectly classified cases than the accuracy metric.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging method ('micro', 'macro', 'weighted', or 'binary').
        
    Returns:
        F1 score between 0.0 and 1.0.
        
    Raises:
        ValueError: If input arrays have different lengths or average is invalid.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    valid_averages = ['micro', 'macro', 'weighted', 'binary']
    if average not in valid_averages:
        raise ValueError(f"average must be one of {valid_averages}")
    
    return float(f1_score(y_true, y_pred, average=average, zero_division=0))


def compute_ece(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE).
    
    ECE measures the difference between predicted confidences and actual
    accuracies across confidence bins. A lower ECE indicates better calibration.
    
    Args:
        confidences: Predicted confidence scores (0.0 to 1.0).
        accuracies: Binary array indicating whether predictions were correct (1) or not (0).
        n_bins: Number of bins for computing ECE.
        
    Returns:
        ECE score between 0.0 and 1.0.
        
    Raises:
        ValueError: If input arrays have different lengths or n_bins is invalid.
    """
    if len(confidences) != len(accuracies):
        raise ValueError("confidences and accuracies must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    total_samples = len(confidences)
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    
    return float(ece)


def compute_collaboration_gain(
    multi_agent_acc: float,
    best_single_acc: float
) -> float:
    """Compute collaboration gain metric.
    
    This metric measures the improvement achieved through multi-agent
    collaboration compared to the best single agent performance.
    
    Args:
        multi_agent_acc: Accuracy of the multi-agent system (0.0 to 1.0).
        best_single_acc: Accuracy of the best single agent (0.0 to 1.0).
        
    Returns:
        Collaboration gain as a percentage improvement.
        Returns 0.0 if best_single_acc is 0.0.
        
    Raises:
        ValueError: If accuracies are not in [0, 1].
    """
    if not 0.0 <= multi_agent_acc <= 1.0:
        raise ValueError("multi_agent_acc must be between 0.0 and 1.0")
    if not 0.0 <= best_single_acc <= 1.0:
        raise ValueError("best_single_acc must be between 0.0 and 1.0")
    
    if best_single_acc == 0.0:
        return 0.0
    
    gain = (multi_agent_acc - best_single_acc) / best_single_acc * 100.0
    return float(gain)


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: Optional[int] = None
) -> np.ndarray:
    """Compute confusion matrix.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        n_classes: Optional number of classes. If None, inferred from data.
        
    Returns:
        Confusion matrix as a 2D numpy array.
        
    Raises:
        ValueError: If input arrays have different lengths.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    if n_classes is None:
        n_classes = max(np.max(y_true), np.max(y_pred)) + 1
    
    confusion_matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    for true_label, pred_label in zip(y_true, y_pred):
        confusion_matrix[int(true_label), int(pred_label)] += 1
    
    return confusion_matrix


def compute_sensitivity_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_class: int = 1
) -> tuple[float, float]:
    """Compute sensitivity and specificity for binary classification.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        positive_class: Label of the positive class.
        
    Returns:
        Tuple of (sensitivity, specificity) between 0.0 and 1.0.
        
    Raises:
        ValueError: If input arrays have different lengths.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    true_positives = np.sum((y_true == positive_class) & (y_pred == positive_class))
    false_negatives = np.sum((y_true == positive_class) & (y_pred != positive_class))
    true_negatives = np.sum((y_true != positive_class) & (y_pred != positive_class))
    false_positives = np.sum((y_true != positive_class) & (y_pred == positive_class))
    
    sensitivity = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0.0
    
    return float(sensitivity), float(specificity)
