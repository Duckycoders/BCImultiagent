"""
BaseAgent - 所有Agent的抽象基类
定义了所有Agent必须实现的接口
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Any
import logging
import uuid
from datetime import datetime
from dataclasses import dataclass


class AgentStatus(Enum):
    """Agent状态枚举"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    PROCESSING = "processing"
    WAITING = "waiting"
    ERROR = "error"
    SHUTDOWN = "shutdown"


class MessageType(Enum):
    """消息类型枚举"""
    DATA = "data"
    CONTROL = "control"
    STATUS = "status"
    FEEDBACK = "feedback"
    QUERY = "query"
    RESPONSE = "response"


class MessagePriority(Enum):
    """消息优先级枚举"""
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    URGENT = 3


@dataclass
class AgentMessage:
    """Agent之间通信的消息数据类"""
    message_id: str
    sender: str
    receiver: str
    timestamp: datetime
    message_type: MessageType
    priority: MessagePriority
    payload: Dict[str, Any]
    metadata: Dict[str, Any]
    
    @classmethod
    def create(cls, sender: str, receiver: str, message_type: MessageType,
               priority: MessagePriority, payload: Dict[str, Any],
               metadata: Dict[str, Any] = None) -> 'AgentMessage':
        """创建新消息"""
        return cls(
            message_id=str(uuid.uuid4()),
            sender=sender,
            receiver=receiver,
            timestamp=datetime.now(),
            message_type=message_type,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )


class BaseAgent(ABC):
    """
    所有Agent的抽象基类
    定义了Agent的基本接口和通用功能
    """
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化Agent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: Agent配置字典
        """
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.status = AgentStatus.IDLE
        self.config = config or {}
        self.logger = logging.getLogger(f"{self.__class__.__name__}_{agent_id}")
        self.message_queue: list[AgentMessage] = []
        
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化Agent
        
        Args:
            config: 配置字典
        """
        self.status = AgentStatus.INITIALIZING
        self.config.update(config)
        self.status = AgentStatus.IDLE
        
    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理输入数据
        
        Args:
            input_data: 输入数据字典
            
        Returns:
            处理结果字典
        """
        pass
        
    def receive_message(self, message: AgentMessage) -> None:
        """
        接收消息
        
        Args:
            message: 接收到的消息对象
        """
        self.message_queue.append(message)
        self.logger.debug(f"Received message from {message.sender}: {message.message_type}")
        
    def send_message(self, target: str, message: AgentMessage) -> None:
        """
        发送消息（基类实现，实际发送逻辑由子类或系统实现）
        
        Args:
            target: 目标Agent ID
            message: 要发送的消息对象
        """
        self.logger.debug(f"Sending message to {target}: {message.message_type}")
        
    def get_status(self) -> AgentStatus:
        """
        获取当前Agent状态
        
        Returns:
            当前状态枚举值
        """
        return self.status
        
    def update_parameters(self, feedback: Dict[str, Any]) -> None:
        """
        根据反馈更新参数
        
        Args:
            feedback: 反馈信息字典
        """
        self.config.update(feedback)
        self.logger.info(f"Parameters updated with feedback: {list(feedback.keys())}")
        
    @abstractmethod
    def shutdown(self) -> None:
        """
        关闭Agent，清理资源
        """
        self.status = AgentStatus.SHUTDOWN
        self.message_queue.clear()
        
    def _set_status(self, status: AgentStatus) -> None:
        """
        设置Agent状态（内部方法）
        
        Args:
            status: 新的状态
        """
        self.status = status
        self.logger.debug(f"Status changed to: {status.value}")
