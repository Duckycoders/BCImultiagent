"""黑板共享记忆系统模块，实现 Agent 间的共享记忆。"""

import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


class Blackboard:
    """黑板类，实现 Agent 间的共享记忆系统。
    
    提供线程安全的共享数据存储，支持多个 Agent 读写和订阅特定部分的数据变化。
    """

    # 预定义的黑板分区
    SECTIONS = [
        "signal_status",
        "features",
        "decode_results",
        "cognitive_state",
        "coordinator_directives",
        "feedback_history"
    ]

    def __init__(self):
        """初始化黑板系统。"""
        self._data: Dict[str, Dict[str, Any]] = {
            section: {} for section in self.SECTIONS
        }
        self._metadata: Dict[str, Dict[str, Dict[str, Any]]] = {
            section: {} for section in self.SECTIONS
        }
        self._subscribers: Dict[str, List[Callable]] = {
            section: [] for section in self.SECTIONS
        }
        self._lock = threading.Lock()

    def read(self, section: str, key: str) -> Optional[Any]:
        """读取指定分区和键的值。
        
        Args:
            section: 黑板分区名称
            key: 数据键
            
        Returns:
            对应的值，如果不存在则返回 None
        """
        with self._lock:
            if section not in self._data:
                return None
            return self._data[section].get(key)

    def write(self, section: str, key: str, value: Any, writer_agent: str) -> None:
        """写入指定分区和键的值。
        
        Args:
            section: 黑板分区名称
            key: 数据键
            value: 要写入的值
            writer_agent: 写入数据的 Agent ID
        """
        with self._lock:
            if section not in self._data:
                self._data[section] = {}
                self._metadata[section] = {}
                self._subscribers[section] = []

            self._data[section][key] = value
            self._metadata[section][key] = {
                "timestamp": datetime.now(),
                "writer": writer_agent
            }

            # 通知订阅者
            for callback in self._subscribers.get(section, []):
                try:
                    callback(section, key, value, writer_agent)
                except Exception as e:
                    # 防止回调异常影响主流程
                    pass

    def subscribe(self, section: str, callback: Callable) -> None:
        """订阅指定分区的数据变化。
        
        Args:
            section: 黑板分区名称
            callback: 数据变化时的回调函数，签名应为:
                     callback(section: str, key: str, value: Any, writer: str) -> None
        """
        with self._lock:
            if section not in self._subscribers:
                self._subscribers[section] = []
            if callback not in self._subscribers[section]:
                self._subscribers[section].append(callback)

    def unsubscribe(self, section: str, callback: Callable) -> None:
        """取消订阅指定分区的数据变化。
        
        Args:
            section: 黑板分区名称
            callback: 要取消的回调函数
        """
        with self._lock:
            if section in self._subscribers and callback in self._subscribers[section]:
                self._subscribers[section].remove(callback)

    def get_section_snapshot(self, section: str) -> Dict[str, Any]:
        """获取指定分区的完整数据快照。
        
        Args:
            section: 黑板分区名称
            
        Returns:
            包含该分区所有数据的字典副本
        """
        with self._lock:
            if section not in self._data:
                return {}
            return dict(self._data[section])

    def get_metadata(self, section: str, key: str) -> Optional[Dict[str, Any]]:
        """获取指定分区和键的元数据。
        
        Args:
            section: 黑板分区名称
            key: 数据键
            
        Returns:
            包含时间戳和写入者的元数据字典，如果不存在则返回 None
        """
        with self._lock:
            if section not in self._metadata:
                return None
            return self._metadata[section].get(key)

    def clear_section(self, section: str) -> None:
        """清空指定分区的所有数据。
        
        Args:
            section: 黑板分区名称
        """
        with self._lock:
            if section in self._data:
                self._data[section] = {}
                self._metadata[section] = {}

    def clear_all(self) -> None:
        """清空所有分区的数据。"""
        with self._lock:
            for section in self._data:
                self._data[section] = {}
                self._metadata[section] = {}
