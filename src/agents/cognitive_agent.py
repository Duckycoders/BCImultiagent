"""
CognitiveAgent - Cognitive State Assessment Agent

Evaluates the user's cognitive state (cognitive load, attention, fatigue)
from EEG spectral features using scientifically validated frequency-band
power ratios.

References:
  - Cognitive load  : theta/alpha ratio (Gevins & Smith, 2003)
  - Attention state : beta/theta ratio + alpha suppression (Pope et al., 1995)
  - Fatigue level   : (theta+alpha)/beta ratio (Lal & Craig, 2002; Eoh et al., 2005)
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from .base_agent import BaseAgent, AgentStatus, AgentMessage


@dataclass
class CognitiveState:
    """Snapshot of a cognitive-state assessment."""
    timestamp: datetime
    cognitive_load: str
    load_score: float
    attention_state: str
    fatigue_level: str
    fatigue_score: float
    state_confidence: float


class CognitiveAgent(BaseAgent):
    """Assess cognitive load, attention, and fatigue from EEG band powers."""

    # Default thresholds (can be overridden via config)
    DEFAULT_LOAD_THRESHOLDS = {"low": 0.8, "high": 1.2}
    DEFAULT_ATTENTION_THRESHOLDS = {"focused": 1.5, "distracted": 1.0}
    DEFAULT_FATIGUE_THRESHOLDS = {"alert": 1.0, "fatigued": 1.5}

    def __init__(self, agent_id: str, agent_name: str,
                 config: Optional[Dict[str, Any]] = None):
        super().__init__(agent_id, agent_name, config)
        cfg = config or {}
        self.cognitive_state_history: List[CognitiveState] = []
        self.max_history_length: int = cfg.get("max_history_length", 100)
        self.sfreq: float = cfg.get("sfreq", 250.0)
        self.n_channels: int = cfg.get("n_channels", 22)

        # Configurable thresholds
        self.load_thresholds = cfg.get(
            "load_thresholds", self.DEFAULT_LOAD_THRESHOLDS)
        self.attention_thresholds = cfg.get(
            "attention_thresholds", self.DEFAULT_ATTENTION_THRESHOLDS)
        self.fatigue_thresholds = cfg.get(
            "fatigue_thresholds", self.DEFAULT_FATIGUE_THRESHOLDS)

    def initialize(self, config: Dict[str, Any]) -> None:
        super().initialize(config)
        self.max_history_length = self.config.get("max_history_length", 100)
        self.sfreq = self.config.get("sfreq", 250.0)
        self.n_channels = self.config.get("n_channels", 22)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate cognitive state from the feature vector produced by
        FeatureAgent.

        Expected keys in *input_data*:
            feature_vector : np.ndarray
            feature_names  : List[str]   (from FeatureAgent)
        """
        self._set_status(AgentStatus.PROCESSING)

        features = input_data.get("feature_vector")
        feature_names = input_data.get("feature_names", [])

        if features is None:
            self.logger.error("No feature_vector found in input")
            self._set_status(AgentStatus.ERROR)
            return {"error": "No features provided"}

        # Extract average band powers across channels
        band_powers = self._extract_band_powers(features, feature_names)

        # Cognitive load — theta / alpha (Gevins & Smith, 2003)
        load_level, load_score = self._assess_cognitive_load(band_powers)

        # Attention — beta / theta + alpha suppression (Pope et al., 1995)
        attention_state, attention_score = self._assess_attention(band_powers)

        # Fatigue — (theta + alpha) / beta (Lal & Craig, 2002)
        fatigue_level, fatigue_score = self._assess_fatigue(band_powers)

        # Confidence based on distance to decision boundaries
        state_confidence = self._compute_state_confidence(
            load_score, attention_score, fatigue_score)

        # Record history
        state = CognitiveState(
            timestamp=datetime.now(),
            cognitive_load=load_level,
            load_score=load_score,
            attention_state=attention_state,
            fatigue_level=fatigue_level,
            fatigue_score=fatigue_score,
            state_confidence=state_confidence,
        )
        self.cognitive_state_history.append(state)
        if len(self.cognitive_state_history) > self.max_history_length:
            self.cognitive_state_history.pop(0)

        self._set_status(AgentStatus.IDLE)

        return {
            "cognitive_load": load_level,
            "load_score": float(load_score),
            "attention_state": attention_state,
            "attention_score": float(attention_score),
            "fatigue_level": fatigue_level,
            "fatigue_score": float(fatigue_score),
            "state_confidence": float(state_confidence),
            "band_powers": {k: float(v) for k, v in band_powers.items()},
            "history_length": len(self.cognitive_state_history),
        }

    # ------------------------------------------------------------------
    # Band-power extraction
    # ------------------------------------------------------------------
    def _extract_band_powers(self, features: np.ndarray,
                             feature_names: List[str]) -> Dict[str, float]:
        """Extract average relative band powers across all channels.

        FeatureAgent stores spectral features with names like:
            ch{i}_spectral_{band}_power
            ch{i}_spectral_{band}_relative
        We average the *relative* powers across channels.
        """
        bands = ["delta", "theta", "alpha", "beta", "gamma"]
        band_powers: Dict[str, float] = {}

        for band in bands:
            suffix = f"_spectral_{band}_relative"
            indices = [i for i, name in enumerate(feature_names)
                       if name.endswith(suffix)]
            if indices:
                band_powers[band] = float(np.mean(features[indices]))
            else:
                # Fallback: if feature_names are unavailable, estimate from
                # the feature vector structure (12 spectral features per ch,
                # relative power is at odd indices within each band block).
                band_powers[band] = 0.2  # uniform prior

        self.logger.debug(f"Band powers: {band_powers}")
        return band_powers

    # ------------------------------------------------------------------
    # Cognitive load  (theta / alpha)
    # ------------------------------------------------------------------
    def _assess_cognitive_load(
            self, band_powers: Dict[str, float]) -> Tuple[str, float]:
        """Theta/alpha ratio as cognitive load index.

        Reference: Gevins & Smith (2003) — frontal theta increases and
        parietal alpha decreases under higher cognitive load.
        """
        theta = band_powers.get("theta", 0.2)
        alpha = band_powers.get("alpha", 0.2)
        ratio = theta / (alpha + 1e-10)

        low_thr = self.load_thresholds["low"]
        high_thr = self.load_thresholds["high"]

        if ratio < low_thr:
            level = "low"
        elif ratio < high_thr:
            level = "medium"
        else:
            level = "high"

        # Normalize score to [0, 1] via sigmoid centred at the midpoint
        midpoint = (low_thr + high_thr) / 2.0
        score = float(1.0 / (1.0 + np.exp(-(ratio - midpoint) * 3.0)))

        self.logger.debug(
            f"Cognitive load: {level} (θ/α={ratio:.3f}, score={score:.3f})")
        return level, score

    # ------------------------------------------------------------------
    # Attention  (beta / theta  ×  alpha suppression)
    # ------------------------------------------------------------------
    def _assess_attention(
            self, band_powers: Dict[str, float]) -> Tuple[str, float]:
        """Beta/theta ratio combined with alpha suppression.

        Reference: Pope et al. (1995) — beta/theta engagement index;
        Klimesch (1999) — alpha ERD as attention marker.
        """
        beta = band_powers.get("beta", 0.2)
        theta = band_powers.get("theta", 0.2)
        alpha = band_powers.get("alpha", 0.2)

        beta_theta = beta / (theta + 1e-10)
        # Alpha suppression: lower alpha → more focused
        alpha_suppression = 1.0 - min(alpha / 0.3, 1.0)
        attention_index = beta_theta * (0.7 + 0.3 * alpha_suppression)

        focused_thr = self.attention_thresholds["focused"]
        distracted_thr = self.attention_thresholds["distracted"]

        if attention_index >= focused_thr:
            state = "focused"
        elif attention_index >= distracted_thr:
            state = "neutral"
        else:
            state = "distracted"

        score = float(np.clip(attention_index / (focused_thr + 0.5), 0, 1))

        self.logger.debug(
            f"Attention: {state} (β/θ={beta_theta:.3f}, idx={attention_index:.3f})")
        return state, score

    # ------------------------------------------------------------------
    # Fatigue  ((theta + alpha) / beta)
    # ------------------------------------------------------------------
    def _assess_fatigue(
            self, band_powers: Dict[str, float]) -> Tuple[str, float]:
        """(Theta + Alpha) / Beta ratio as fatigue index.

        Reference: Lal & Craig (2002), Eoh et al. (2005) — slow-wave
        activity increases relative to beta during drowsiness / fatigue.
        """
        theta = band_powers.get("theta", 0.2)
        alpha = band_powers.get("alpha", 0.2)
        beta = band_powers.get("beta", 0.2)

        fatigue_index = (theta + alpha) / (beta + 1e-10)

        alert_thr = self.fatigue_thresholds["alert"]
        fatigued_thr = self.fatigue_thresholds["fatigued"]

        if fatigue_index < alert_thr:
            level = "alert"
        elif fatigue_index < fatigued_thr:
            level = "mild_fatigue"
        else:
            level = "fatigued"

        score = float(np.clip(fatigue_index / (fatigued_thr + 0.5), 0, 1))

        self.logger.debug(
            f"Fatigue: {level} ((θ+α)/β={fatigue_index:.3f}, score={score:.3f})")
        return level, score

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------
    def _compute_state_confidence(self, load_score: float,
                                  attention_score: float,
                                  fatigue_score: float) -> float:
        """Confidence based on distance to decision boundaries and
        historical consistency."""
        # Distance-based component: scores near 0.5 are uncertain
        boundary_distances = [
            abs(load_score - 0.5),
            abs(attention_score - 0.5),
            abs(fatigue_score - 0.5),
        ]
        distance_confidence = float(np.mean(boundary_distances) * 2.0)
        distance_confidence = min(distance_confidence, 1.0)

        # Historical consistency component
        history_confidence = 0.5
        if len(self.cognitive_state_history) >= 3:
            recent = self.cognitive_state_history[-3:]
            load_var = np.var([s.load_score for s in recent])
            history_confidence = float(1.0 / (1.0 + load_var * 5.0))

        final = 0.6 * distance_confidence + 0.4 * history_confidence
        return float(np.clip(final, 0.1, 1.0))

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------
    def get_cognitive_trend(self, window_size: int = 10) -> Dict[str, Any]:
        if len(self.cognitive_state_history) < window_size:
            return {"error": "Insufficient history"}

        recent = self.cognitive_state_history[-window_size:]
        load_scores = [s.load_score for s in recent]
        load_trend = float(np.polyfit(range(len(load_scores)), load_scores, 1)[0])

        attention_counts: Dict[str, int] = {}
        for s in recent:
            attention_counts[s.attention_state] = (
                attention_counts.get(s.attention_state, 0) + 1)

        return {
            "load_trend": load_trend,
            "avg_load_score": float(np.mean(load_scores)),
            "attention_distribution": attention_counts,
            "window_size": window_size,
        }

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------
    def receive_message(self, message: AgentMessage) -> None:
        super().receive_message(message)

    def send_message(self, target: str, message: AgentMessage) -> None:
        super().send_message(target, message)

    def get_status(self) -> AgentStatus:
        return super().get_status()

    def update_parameters(self, feedback: Dict[str, Any]) -> None:
        super().update_parameters(feedback)

    def shutdown(self) -> None:
        super().shutdown()
        self.cognitive_state_history.clear()