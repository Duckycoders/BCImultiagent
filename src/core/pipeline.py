"""System pipeline for BCI Multi-Agent System.

This module provides the main pipeline class that orchestrates all agents
and communication components in the BCI Multi-Agent Cognitive Architecture.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from src.agents.signal_agent import SignalAgent
from src.agents.feature_agent import FeatureAgent
from src.agents.decode_agent import DecodeAgent
from src.agents.cognitive_agent import CognitiveAgent
from src.agents.coordinator_agent import CoordinatorAgent
from src.agents.feedback_agent import FeedbackAgent
from src.agents.base_agent import BaseAgent, AgentStatus
from src.communication.blackboard import Blackboard
from src.communication.pubsub import PubSubBus
from src.communication.message import AgentMessage, MessageType
from src.core.config import SystemConfig, AgentConfig
from src.core.logger import AgentLogger, setup_logger


def _build_agent_config_dict(agent_config: AgentConfig, data_config: Any) -> Dict[str, Any]:
    """Convert an AgentConfig dataclass to a flat dict suitable for Agent constructors.

    Args:
        agent_config: The AgentConfig dataclass instance.
        data_config: The DataConfig dataclass instance for shared data params.

    Returns:
        A flat configuration dictionary.
    """
    config_dict: Dict[str, Any] = {}
    config_dict.update(agent_config.model_config.hyperparameters)
    config_dict.update(agent_config.agent_specific_params)
    config_dict["model_type"] = agent_config.model_config.model_type
    config_dict["model_path"] = agent_config.model_config.model_path
    config_dict["learning_rate"] = agent_config.update_config.learning_rate
    config_dict["batch_size"] = agent_config.update_config.batch_size
    config_dict["sfreq"] = data_config.sampling_rate
    config_dict["n_channels"] = data_config.n_channels
    return config_dict


class BCIMACAPipeline:
    """Main pipeline class for the BCI Multi-Agent Cognitive Architecture.

    Orchestrates 6 specialized agents (Signal, Feature, Decode, Cognitive,
    Coordinator, Feedback) with shared Blackboard memory and PubSub
    communication bus.
    """

    AGENT_REGISTRY = {
        "signal_agent": SignalAgent,
        "feature_agent": FeatureAgent,
        "decode_agent": DecodeAgent,
        "cognitive_agent": CognitiveAgent,
        "coordinator_agent": CoordinatorAgent,
        "feedback_agent": FeedbackAgent,
    }

    AGENT_DISPLAY_NAMES = {
        "signal_agent": "SignalAgent",
        "feature_agent": "FeatureAgent",
        "decode_agent": "DecodeAgent",
        "cognitive_agent": "CognitiveAgent",
        "coordinator_agent": "CoordinatorAgent",
        "feedback_agent": "FeedbackAgent",
    }

    def __init__(self) -> None:
        """Initialize the pipeline with empty state."""
        self.config: Optional[SystemConfig] = None
        self.blackboard: Optional[Blackboard] = None
        self.pubsub: Optional[PubSubBus] = None
        self.agents: Dict[str, BaseAgent] = {}
        self.logger = setup_logger("pipeline")
        self._initialized = False

    def initialize(self, config: SystemConfig) -> None:
        """Initialize all agents and communication components.

        Args:
            config: System configuration object.
        """
        if self._initialized:
            self.logger.warning("Pipeline already initialized, shutting down first")
            self.shutdown()

        self.config = config
        self.logger.info(
            f"Initializing {config.system_name} v{config.system_version}"
        )

        # Initialize communication components
        self.blackboard = Blackboard()
        self.pubsub = PubSubBus()

        # Initialize each specialized agent
        agent_config_map = {
            "signal_agent": config.signal_agent,
            "feature_agent": config.feature_agent,
            "decode_agent": config.decode_agent,
            "cognitive_agent": config.cognitive_agent,
            "coordinator_agent": config.coordinator_agent,
            "feedback_agent": config.feedback_agent,
        }

        for agent_id, agent_config in agent_config_map.items():
            if not agent_config.enabled:
                self.logger.info(f"Agent {agent_id} is disabled, skipping")
                continue

            agent_cls = self.AGENT_REGISTRY[agent_id]
            agent_name = self.AGENT_DISPLAY_NAMES[agent_id]
            flat_config = _build_agent_config_dict(agent_config, config.data)

            agent = agent_cls(
                agent_id=agent_id,
                agent_name=agent_name,
                config=flat_config,
            )
            agent.initialize(flat_config)
            self.agents[agent_id] = agent
            self.logger.info(f"Agent {agent_id} ({agent_name}) initialized")

        self._initialized = True
        self.logger.info(
            f"Pipeline initialized with {len(self.agents)} active agents: "
            f"{list(self.agents.keys())}"
        )

    def train(
        self,
        train_data: np.ndarray,
        train_labels: np.ndarray,
    ) -> Dict[str, Any]:
        """Train the pipeline's decode agent using preprocessed features.

        Runs each training trial through Signal Agent and Feature Agent to
        extract features, then trains the Decode Agent classifier.

        Args:
            train_data: Training EEG data, shape (n_trials, n_channels, n_samples).
            train_labels: Training labels, shape (n_trials,).

        Returns:
            Dictionary containing training results (accuracy, n_classes, etc.).

        Raises:
            RuntimeError: If pipeline is not initialized.
        """
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        self.logger.info(f"Training with {len(train_data)} trials")

        all_features: List[np.ndarray] = []
        all_cleaned_data: List[np.ndarray] = []
        sfreq = self.config.data.sampling_rate if self.config else 250.0

        for trial_idx in range(len(train_data)):
            signal_output = self._run_signal_agent(train_data[trial_idx])
            feature_output = self._run_feature_agent(
                signal_output["cleaned_data"], sfreq
            )
            all_features.append(feature_output["feature_vector"])
            all_cleaned_data.append(signal_output["cleaned_data"])

        features_array = np.array(all_features)
        cleaned_data_array = np.array(all_cleaned_data)

        decode_agent = self.agents.get("decode_agent")
        if decode_agent is None:
            raise RuntimeError("Decode agent is not available for training")

        # 根据模型类型选择训练数据
        model_type = decode_agent.config.get("model_type", "lda")
        if model_type == "eegnet":
            # EEGNet 模式使用 cleaned_data
            train_result = decode_agent.train(cleaned_data_array, train_labels)
        else:
            # LDA 模式使用 features_array
            train_result = decode_agent.train(features_array, train_labels)
        
        self.logger.info(
            f"Training completed — accuracy: {train_result.get('train_accuracy', 'N/A')}"
        )
        return train_result

    def run_offline(
        self, eeg_data: np.ndarray, events: np.ndarray
    ) -> Dict[str, Any]:
        """Run the full multi-agent pipeline in offline mode.

        Args:
            eeg_data: EEG data array of shape (n_trials, n_channels, n_samples).
            events: Event/label array of shape (n_trials,) or (n_trials, 3).

        Returns:
            Dictionary containing predictions, confidences, and per-trial results.

        Raises:
            RuntimeError: If pipeline is not initialized.
        """
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        self.logger.info(f"Running offline mode with {len(eeg_data)} trials")

        results: Dict[str, Any] = {
            "predictions": [],
            "confidences": [],
            "cognitive_states": [],
            "trial_results": [],
        }

        for trial_idx in range(len(eeg_data)):
            trial_result = self.run_single_trial(
                {
                    "data": eeg_data[trial_idx],
                    "event": events[trial_idx] if events is not None else None,
                    "trial_id": trial_idx,
                }
            )
            results["trial_results"].append(trial_result)

            if "prediction" in trial_result:
                results["predictions"].append(trial_result["prediction"])
            if "confidence" in trial_result:
                results["confidences"].append(trial_result["confidence"])
            if "cognitive_state" in trial_result:
                results["cognitive_states"].append(trial_result["cognitive_state"])

        self.logger.info("Offline mode processing completed")
        return results

    def run_single_trial(self, trial_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single trial through the full multi-agent pipeline.

        Processing order:
        1. Signal Agent — preprocess raw EEG
        2. Feature Agent — extract features
        3. Decode Agent — classify intent
        4. Cognitive Agent — assess cognitive state
        5. Coordinator Agent — fuse results and resolve conflicts
        6. Feedback Agent — evaluate and trigger updates

        Args:
            trial_data: Dictionary with keys 'data', 'event', 'trial_id'.

        Returns:
            Dictionary containing the trial's processing results.

        Raises:
            RuntimeError: If pipeline is not initialized.
        """
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        trial_id = trial_data.get("trial_id", "unknown")
        raw_data = trial_data["data"]
        sfreq = self.config.data.sampling_rate if self.config else 250.0

        result: Dict[str, Any] = {
            "trial_id": trial_id,
            "event": trial_data.get("event"),
            "intermediate_results": {},
        }

        # Step 1: Signal Agent — preprocess
        signal_output = self._run_signal_agent(raw_data)
        result["intermediate_results"]["signal_agent"] = signal_output
        self.blackboard.write("signal_status", "latest_output", signal_output, "signal_agent")

        signal_quality = np.mean(signal_output.get("channel_quality_scores", [1.0]))

        # Step 2: Feature Agent — extract features
        feature_output = self._run_feature_agent(signal_output["cleaned_data"], sfreq)
        result["intermediate_results"]["feature_agent"] = feature_output
        self.blackboard.write("features", "latest_output", feature_output, "feature_agent")

        # Step 3: Decode Agent — classify
        decode_output = self._run_decode_agent(signal_output["cleaned_data"], feature_output["feature_vector"])
        result["intermediate_results"]["decode_agent"] = decode_output
        self.blackboard.write("decode_results", "latest_output", decode_output, "decode_agent")

        if "predicted_class" in decode_output:
            result["prediction"] = decode_output["predicted_class"]
        if "confidence_score" in decode_output:
            result["confidence"] = decode_output["confidence_score"]

        # Step 4: Cognitive Agent — assess cognitive state
        cognitive_output = self._run_cognitive_agent(
            feature_output["feature_vector"], feature_output.get("feature_names", []), decode_output
        )
        result["intermediate_results"]["cognitive_agent"] = cognitive_output
        result["cognitive_state"] = cognitive_output
        self.blackboard.write("cognitive_state", "latest_output", cognitive_output, "cognitive_agent")

        # Step 5: Coordinator Agent — fuse and resolve conflicts
        coordinator_output = self._run_coordinator_agent(
            signal_quality=signal_quality,
            decode_output=decode_output,
            cognitive_output=cognitive_output,
        )
        result["intermediate_results"]["coordinator_agent"] = coordinator_output
        self.blackboard.write(
            "coordinator_directives", "latest_output", coordinator_output, "coordinator_agent"
        )

        # Override prediction with coordinator's final decision if available
        if "final_decision" in coordinator_output:
            result["prediction"] = coordinator_output["final_decision"]
        if "decision_confidence" in coordinator_output:
            result["confidence"] = coordinator_output["decision_confidence"]

        # Step 6: Feedback Agent — evaluate performance
        feedback_output = self._run_feedback_agent(
            result.get("prediction"), trial_data.get("event")
        )
        result["intermediate_results"]["feedback_agent"] = feedback_output
        self.blackboard.write("feedback_history", "latest_output", feedback_output, "feedback_agent")

        return result

    # ── Private helper methods for running each agent ──

    def _run_signal_agent(self, raw_data: np.ndarray) -> Dict[str, Any]:
        """Run Signal Agent on raw EEG data.

        Args:
            raw_data: Raw EEG array of shape (n_channels, n_samples).

        Returns:
            Signal Agent output dict with cleaned_data, channel_quality_scores, etc.
        """
        agent = self.agents.get("signal_agent")
        if agent is None:
            return {"cleaned_data": raw_data, "channel_quality_scores": np.ones(raw_data.shape[0])}

        try:
            return agent.process({"raw_data": raw_data})
        except Exception as exc:
            self.logger.error(f"Signal Agent error: {exc}", exc_info=True)
            return {"cleaned_data": raw_data, "channel_quality_scores": np.ones(raw_data.shape[0])}

    def _run_feature_agent(
        self, cleaned_data: np.ndarray, sfreq: float
    ) -> Dict[str, Any]:
        """Run Feature Agent on cleaned EEG data.

        Args:
            cleaned_data: Cleaned EEG array of shape (n_channels, n_samples).
            sfreq: Sampling frequency in Hz.

        Returns:
            Feature Agent output dict with feature_vector, feature_names, etc.
        """
        agent = self.agents.get("feature_agent")
        if agent is None:
            flat_features = cleaned_data.flatten()
            return {"feature_vector": flat_features, "feature_names": [], "feature_importance": {}}

        try:
            return agent.process({"cleaned_data": cleaned_data, "sfreq": sfreq})
        except Exception as exc:
            self.logger.error(f"Feature Agent error: {exc}", exc_info=True)
            flat_features = cleaned_data.flatten()
            return {"feature_vector": flat_features, "feature_names": [], "feature_importance": {}}

    def _run_decode_agent(self, cleaned_data: np.ndarray, feature_vector: np.ndarray) -> Dict[str, Any]:
        """Run Decode Agent on extracted features and cleaned data.

        Args:
            cleaned_data: Cleaned EEG data from Signal Agent.
            feature_vector: Feature vector from Feature Agent.

        Returns:
            Decode Agent output dict with predicted_class, confidence_score, etc.
        """
        agent = self.agents.get("decode_agent")
        if agent is None:
            return {"predicted_class": 0, "confidence_score": 0.0, "class_probabilities": []}

        try:
            return agent.process({"cleaned_data": cleaned_data, "feature_vector": feature_vector})
        except Exception as exc:
            self.logger.error(f"Decode Agent error: {exc}", exc_info=True)
            return {"predicted_class": 0, "confidence_score": 0.0, "class_probabilities": []}

    def _run_cognitive_agent(
        self, feature_vector: np.ndarray, feature_names: List[str], decode_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run Cognitive Agent to assess cognitive state.

        Args:
            feature_vector: Feature vector from Feature Agent.
            feature_names: Feature names from Feature Agent.
            decode_results: Output from Decode Agent.

        Returns:
            Cognitive Agent output dict with cognitive_load, attention_state, etc.
        """
        agent = self.agents.get("cognitive_agent")
        if agent is None:
            return {
                "cognitive_load": "medium",
                "load_score": 0.5,
                "attention_state": "focused",
                "state_confidence": 0.5,
            }

        try:
            return agent.process(
                {"feature_vector": feature_vector, "feature_names": feature_names, "decode_results": decode_results}
            )
        except Exception as exc:
            self.logger.error(f"Cognitive Agent error: {exc}", exc_info=True)
            return {
                "cognitive_load": "medium",
                "load_score": 0.5,
                "attention_state": "focused",
                "state_confidence": 0.5,
            }

    def _run_coordinator_agent(
        self,
        signal_quality: float,
        decode_output: Dict[str, Any],
        cognitive_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run Coordinator Agent to fuse results and resolve conflicts.

        Args:
            signal_quality: Average signal quality score (0-1).
            decode_output: Output from Decode Agent.
            cognitive_output: Output from Cognitive Agent.

        Returns:
            Coordinator Agent output dict with final_decision, scheduling_strategy, etc.
        """
        agent = self.agents.get("coordinator_agent")
        if agent is None:
            return {
                "final_decision": decode_output.get("predicted_class", 0),
                "decision_confidence": decode_output.get("confidence_score", 0.0),
                "scheduling_strategy": "normal",
                "conflict_report": {},
            }

        try:
            return agent.process(
                {
                    "signal_quality": signal_quality,
                    "decode_output": decode_output,
                    "cognitive_output": cognitive_output,
                }
            )
        except Exception as exc:
            self.logger.error(f"Coordinator Agent error: {exc}", exc_info=True)
            return {
                "final_decision": decode_output.get("predicted_class", 0),
                "decision_confidence": decode_output.get("confidence_score", 0.0),
                "scheduling_strategy": "normal",
                "conflict_report": {},
            }

    def _run_feedback_agent(
        self, prediction: Any, ground_truth: Any
    ) -> Dict[str, Any]:
        """Run Feedback Agent to evaluate performance and trigger updates.

        Args:
            prediction: The system's prediction for this trial.
            ground_truth: The ground truth label (may be None during online use).

        Returns:
            Feedback Agent output dict with performance_metrics, update_dispatched, etc.
        """
        agent = self.agents.get("feedback_agent")
        if agent is None:
            return {"performance_metrics": {}, "update_dispatched": False, "update_details": {}}

        try:
            return agent.process(
                {
                    "user_feedback": {"ground_truth": ground_truth},
                    "system_output": {"prediction": prediction},
                }
            )
        except Exception as exc:
            self.logger.error(f"Feedback Agent error: {exc}", exc_info=True)
            return {"performance_metrics": {}, "update_dispatched": False, "update_details": {}}

    def shutdown(self) -> None:
        """Safely shutdown all agents and communication components."""
        if not self._initialized:
            self.logger.warning("Pipeline not initialized, nothing to shutdown")
            return

        self.logger.info("Shutting down pipeline")

        for agent_id, agent in self.agents.items():
            try:
                agent.shutdown()
                self.logger.info(f"Agent {agent_id} shut down")
            except Exception as exc:
                self.logger.error(f"Error shutting down {agent_id}: {exc}")

        self.agents.clear()

        if self.blackboard is not None:
            self.blackboard.clear_all()
            self.blackboard = None

        if self.pubsub is not None:
            self.pubsub.clear_all()
            self.pubsub = None

        self._initialized = False
        self.logger.info("Pipeline shutdown completed")

    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the pipeline and all agents.

        Returns:
            Dictionary containing pipeline and agent status information.
        """
        agent_statuses = {}
        for agent_id, agent in self.agents.items():
            agent_statuses[agent_id] = agent.get_status().value

        return {
            "initialized": self._initialized,
            "config": {
                "system_name": self.config.system_name if self.config else None,
                "system_version": self.config.system_version if self.config else None,
            },
            "active_agents": list(self.agents.keys()),
            "agent_statuses": agent_statuses,
            "blackboard_available": self.blackboard is not None,
            "pubsub_available": self.pubsub is not None,
        }