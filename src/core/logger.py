"""Logging system for BCI Multi-Agent System.

This module provides logging functionality with agent-specific capabilities
for decision auditing and communication tracking.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import json


def setup_logger(
    name: str,
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> logging.Logger:
    """Setup and configure a logger instance.
    
    Args:
        name: Name of the logger.
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional path to log file. If None, only console logging is used.
        
    Returns:
        logging.Logger: Configured logger instance.
        
    Raises:
        ValueError: If log_level is invalid.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    if logger.handlers:
        logger.handlers.clear()
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class AgentLogger:
    """Agent-specific logger with decision auditing and communication tracking.
    
    This class provides specialized logging capabilities for agents in the
    BCI Multi-Agent System, including decision audit trails and communication
    event logging.
    """
    
    def __init__(
        self,
        agent_id: str,
        log_level: str = "INFO",
        log_file: Optional[str] = None
    ) -> None:
        """Initialize the AgentLogger.
        
        Args:
            agent_id: Unique identifier for the agent.
            log_level: Logging level for the agent.
            log_file: Optional path to agent-specific log file.
            
        Raises:
            ValueError: If agent_id is empty.
        """
        if not agent_id or not isinstance(agent_id, str):
            raise ValueError("agent_id must be a non-empty string")
        
        self.agent_id = agent_id
        self.logger = setup_logger(f"agent.{agent_id}", log_level, log_file)
        self._decision_log: list[dict[str, Any]] = []
        self._communication_log: list[dict[str, Any]] = []
    
    def log_decision(
        self,
        decision: str,
        rationale: str,
        confidence: float
    ) -> None:
        """Log a decision made by the agent for audit purposes.
        
        Args:
            decision: The decision made by the agent.
            rationale: The reasoning behind the decision.
            confidence: Confidence score of the decision (0.0 to 1.0).
            
        Raises:
            ValueError: If confidence is not in [0, 1].
        """
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        
        timestamp = datetime.now().isoformat()
        decision_entry = {
            "timestamp": timestamp,
            "agent_id": self.agent_id,
            "decision": decision,
            "rationale": rationale,
            "confidence": confidence
        }
        
        self._decision_log.append(decision_entry)
        
        self.logger.info(
            f"Decision: {decision} | "
            f"Rationale: {rationale} | "
            f"Confidence: {confidence:.3f}"
        )
    
    def log_communication(
        self,
        receiver: str,
        message_type: str,
        message_content: Optional[dict[str, Any]] = None
    ) -> None:
        """Log a communication event between agents.
        
        Args:
            receiver: The ID of the receiving agent.
            message_type: Type of the message being sent.
            message_content: Optional content of the message.
            
        Raises:
            ValueError: If receiver or message_type is empty.
        """
        if not receiver or not isinstance(receiver, str):
            raise ValueError("receiver must be a non-empty string")
        if not message_type or not isinstance(message_type, str):
            raise ValueError("message_type must be a non-empty string")
        
        timestamp = datetime.now().isoformat()
        comm_entry = {
            "timestamp": timestamp,
            "sender": self.agent_id,
            "receiver": receiver,
            "message_type": message_type,
            "message_content": message_content or {}
        }
        
        self._communication_log.append(comm_entry)
        
        self.logger.info(
            f"Communication to {receiver} | "
            f"Type: {message_type} | "
            f"Content: {json.dumps(message_content, default=str) if message_content else '{}'}"
        )
    
    def log_info(self, message: str) -> None:
        """Log an informational message.
        
        Args:
            message: The message to log.
        """
        self.logger.info(message)
    
    def log_warning(self, message: str) -> None:
        """Log a warning message.
        
        Args:
            message: The message to log.
        """
        self.logger.warning(message)
    
    def log_error(self, message: str, exc_info: bool = False) -> None:
        """Log an error message.
        
        Args:
            message: The error message to log.
            exc_info: Whether to include exception information.
        """
        self.logger.error(message, exc_info=exc_info)
    
    def log_debug(self, message: str) -> None:
        """Log a debug message.
        
        Args:
            message: The message to log.
        """
        self.logger.debug(message)
    
    def get_decision_log(self) -> list[dict[str, Any]]:
        """Get the complete decision audit log.
        
        Returns:
            List of decision entries.
        """
        return self._decision_log.copy()
    
    def get_communication_log(self) -> list[dict[str, Any]]:
        """Get the complete communication log.
        
        Returns:
            List of communication entries.
        """
        return self._communication_log.copy()
    
    def clear_logs(self) -> None:
        """Clear all stored logs."""
        self._decision_log.clear()
        self._communication_log.clear()
        self.logger.info("Logs cleared")
    
    def export_decision_log(self, file_path: str) -> None:
        """Export decision log to a JSON file.
        
        Args:
            file_path: Path to the output JSON file.
        """
        output_path = Path(file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self._decision_log, f, indent=2, default=str)
        
        self.logger.info(f"Decision log exported to {file_path}")
    
    def export_communication_log(self, file_path: str) -> None:
        """Export communication log to a JSON file.
        
        Args:
            file_path: Path to the output JSON file.
        """
        output_path = Path(file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self._communication_log, f, indent=2, default=str)
        
        self.logger.info(f"Communication log exported to {file_path}")
