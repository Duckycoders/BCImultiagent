"""Configuration management module for BCI Multi-Agent System.

This module provides configuration loading and management functionality using
dataclasses and YAML files.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelConfig:
    """Configuration for agent models."""
    
    model_type: str = "default"
    model_path: Optional[str] = None
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Validate model configuration."""
        if not isinstance(self.model_type, str):
            raise TypeError("model_type must be a string")
        if self.model_path is not None and not isinstance(self.model_path, str):
            raise TypeError("model_path must be a string or None")


@dataclass
class UpdateConfig:
    """Configuration for agent update mechanisms."""
    
    update_frequency: int = 1
    learning_rate: float = 0.001
    batch_size: int = 32
    validation_split: float = 0.2
    
    def __post_init__(self) -> None:
        """Validate update configuration."""
        if self.update_frequency <= 0:
            raise ValueError("update_frequency must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 <= self.validation_split < 1:
            raise ValueError("validation_split must be in [0, 1)")


@dataclass
class AgentConfig:
    """Base configuration for agents."""
    
    enabled: bool = True
    model_config: ModelConfig = field(default_factory=ModelConfig)
    update_config: UpdateConfig = field(default_factory=UpdateConfig)
    agent_specific_params: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Validate agent configuration."""
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if not isinstance(self.model_config, ModelConfig):
            raise TypeError("model_config must be a ModelConfig instance")
        if not isinstance(self.update_config, UpdateConfig):
            raise TypeError("update_config must be an UpdateConfig instance")


@dataclass
class BlackboardConfig:
    """Configuration for blackboard communication."""
    
    enabled: bool = True
    max_size: int = 1000
    ttl_seconds: Optional[int] = None
    
    def __post_init__(self) -> None:
        """Validate blackboard configuration."""
        if self.max_size <= 0:
            raise ValueError("max_size must be positive")
        if self.ttl_seconds is not None and self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")


@dataclass
class PubSubConfig:
    """Configuration for publish-subscribe communication."""
    
    enabled: bool = True
    max_queue_size: int = 100
    retry_attempts: int = 3
    
    def __post_init__(self) -> None:
        """Validate pubsub configuration."""
        if self.max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")
        if self.retry_attempts < 0:
            raise ValueError("retry_attempts must be non-negative")


@dataclass
class CommunicationConfig:
    """Configuration for communication components."""
    
    blackboard: BlackboardConfig = field(default_factory=BlackboardConfig)
    pubsub: PubSubConfig = field(default_factory=PubSubConfig)
    
    def __post_init__(self) -> None:
        """Validate communication configuration."""
        if not isinstance(self.blackboard, BlackboardConfig):
            raise TypeError("blackboard must be a BlackboardConfig instance")
        if not isinstance(self.pubsub, PubSubConfig):
            raise TypeError("pubsub must be a PubSubConfig instance")


@dataclass
class DataConfig:
    """Configuration for data processing."""
    
    sampling_rate: float = 250.0
    n_channels: int = 22
    epoch_tmin: float = -0.5
    epoch_tmax: float = 4.0
    frequency_bands: Dict[str, tuple] = field(
        default_factory=lambda: {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 100)
        }
    )
    
    def __post_init__(self) -> None:
        """Validate data configuration."""
        if self.sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if self.n_channels <= 0:
            raise ValueError("n_channels must be positive")
        if self.epoch_tmin >= self.epoch_tmax:
            raise ValueError("epoch_tmin must be less than epoch_tmax")


@dataclass
class SystemConfig:
    """Main configuration class for the BCI Multi-Agent System."""
    
    system_name: str = "BCI-MACA"
    system_version: str = "1.0.0"
    signal_agent: AgentConfig = field(default_factory=AgentConfig)
    feature_agent: AgentConfig = field(default_factory=AgentConfig)
    decode_agent: AgentConfig = field(default_factory=AgentConfig)
    cognitive_agent: AgentConfig = field(default_factory=AgentConfig)
    coordinator_agent: AgentConfig = field(default_factory=AgentConfig)
    feedback_agent: AgentConfig = field(default_factory=AgentConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def __post_init__(self) -> None:
        """Validate system configuration."""
        if not isinstance(self.system_name, str):
            raise TypeError("system_name must be a string")
        if not isinstance(self.system_version, str):
            raise TypeError("system_version must be a string")
        
        agent_configs = [
            self.signal_agent, self.feature_agent, self.decode_agent,
            self.cognitive_agent, self.coordinator_agent, self.feedback_agent
        ]
        for i, agent_config in enumerate(agent_configs):
            if not isinstance(agent_config, AgentConfig):
                raise TypeError(f"Agent config at index {i} must be an AgentConfig instance")


def load_config(yaml_path: str) -> SystemConfig:
    """Load configuration from a YAML file.
    
    Args:
        yaml_path: Path to the YAML configuration file.
        
    Returns:
        SystemConfig: Loaded configuration object.
        
    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML file contains invalid configuration.
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    if config_dict is None:
        config_dict = {}
    
    return _dict_to_system_config(config_dict)


def _dict_to_system_config(config_dict: Dict[str, Any]) -> SystemConfig:
    """Convert a dictionary to SystemConfig.
    
    Args:
        config_dict: Dictionary containing configuration data.
        
    Returns:
        SystemConfig: Converted configuration object.
    """
    system_config = SystemConfig()
    
    # 支持两种格式: 顶层 system_name 或嵌套 system.system_name
    system_section = config_dict.get("system", {})
    if isinstance(system_section, dict):
        if "system_name" in system_section:
            system_config.system_name = system_section["system_name"]
        if "system_version" in system_section:
            system_config.system_version = system_section["system_version"]
    if "system_name" in config_dict:
        system_config.system_name = config_dict["system_name"]
    if "system_version" in config_dict:
        system_config.system_version = config_dict["system_version"]
    
    agent_names = [
        "signal_agent", "feature_agent", "decode_agent",
        "cognitive_agent", "coordinator_agent", "feedback_agent"
    ]
    for agent_name in agent_names:
        if agent_name in config_dict:
            agent_dict = config_dict[agent_name]
            agent_config = AgentConfig()
            
            if "enabled" in agent_dict:
                agent_config.enabled = agent_dict["enabled"]
            if "model_config" in agent_dict:
                model_dict = agent_dict["model_config"]
                agent_config.model_config = ModelConfig(
                    model_type=model_dict.get("model_type", "default"),
                    model_path=model_dict.get("model_path"),
                    hyperparameters=model_dict.get("hyperparameters", {})
                )
            if "update_config" in agent_dict:
                update_dict = agent_dict["update_config"]
                agent_config.update_config = UpdateConfig(
                    update_frequency=update_dict.get("update_frequency", 1),
                    learning_rate=update_dict.get("learning_rate", 0.001),
                    batch_size=update_dict.get("batch_size", 32),
                    validation_split=update_dict.get("validation_split", 0.2)
                )
            if "agent_specific_params" in agent_dict:
                agent_config.agent_specific_params = agent_dict["agent_specific_params"]
            
            setattr(system_config, agent_name, agent_config)
    
    if "communication" in config_dict:
        comm_dict = config_dict["communication"]
        comm_config = CommunicationConfig()
        
        if "blackboard" in comm_dict:
            bb_dict = comm_dict["blackboard"]
            comm_config.blackboard = BlackboardConfig(
                enabled=bb_dict.get("enabled", True),
                max_size=bb_dict.get("max_size", 1000),
                ttl_seconds=bb_dict.get("ttl_seconds")
            )
        if "pubsub" in comm_dict:
            ps_dict = comm_dict["pubsub"]
            comm_config.pubsub = PubSubConfig(
                enabled=ps_dict.get("enabled", True),
                max_queue_size=ps_dict.get("max_queue_size", 100),
                retry_attempts=ps_dict.get("retry_attempts", 3)
            )
        
        system_config.communication = comm_config
    
    if "data" in config_dict:
        data_dict = config_dict["data"]
        system_config.data = DataConfig(
            sampling_rate=data_dict.get("sampling_rate", 250.0),
            n_channels=data_dict.get("n_channels", 22),
            epoch_tmin=data_dict.get("epoch_tmin", -0.5),
            epoch_tmax=data_dict.get("epoch_tmax", 4.0),
            frequency_bands=data_dict.get(
                "frequency_bands",
                {
                    "delta": (0.5, 4),
                    "theta": (4, 8),
                    "alpha": (8, 13),
                    "beta": (13, 30),
                    "gamma": (30, 100)
                }
            )
        )
    
    return system_config


def get_default_config() -> SystemConfig:
    """Get the default system configuration.
    
    Returns:
        SystemConfig: Default configuration object.
    """
    return SystemConfig()
