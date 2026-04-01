"""消息定义模块，定义 Agent 间通信使用的消息结构和类型。"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional


class MessageType(Enum):
    """消息类型枚举。"""
    DATA = "data"
    COMMAND = "command"
    QUERY = "query"
    RESPONSE = "response"
    EVENT = "event"
    HEARTBEAT = "heartbeat"


class MessagePriority(Enum):
    """消息优先级枚举，数值越高优先级越高。"""
    LOW = 0
    NORMAL = 3
    HIGH = 6
    CRITICAL = 9


@dataclass
class AgentMessage:
    """Agent 间通信的消息数据类。
    
    包含消息的所有必要信息，包括发送者、接收者、时间戳、类型、优先级和负载。
    """
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = ""
    receiver: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    message_type: MessageType = MessageType.DATA
    priority: MessagePriority = MessagePriority.NORMAL
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create_data_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建数据类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 消息负载数据
            priority: 消息优先级，默认为 NORMAL
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.DATA,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )

    @classmethod
    def create_command_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.HIGH,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建命令类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 命令参数
            priority: 消息优先级，默认为 HIGH
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.COMMAND,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )

    @classmethod
    def create_event_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建事件类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 事件数据
            priority: 消息优先级，默认为 NORMAL
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.EVENT,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )

    @classmethod
    def create_query_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建查询类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 查询参数
            priority: 消息优先级，默认为 NORMAL
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.QUERY,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )

    @classmethod
    def create_response_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建响应类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 响应数据
            priority: 消息优先级，默认为 NORMAL
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.RESPONSE,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )

    @classmethod
    def create_heartbeat_message(
        cls,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.LOW,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentMessage":
        """创建心跳类型消息。
        
        Args:
            sender: 发送者 ID
            receiver: 接收者 ID
            payload: 心跳数据
            priority: 消息优先级，默认为 LOW
            metadata: 消息元数据
            
        Returns:
            创建的 AgentMessage 对象
        """
        return cls(
            sender=sender,
            receiver=receiver,
            message_type=MessageType.HEARTBEAT,
            priority=priority,
            payload=payload,
            metadata=metadata or {}
        )
