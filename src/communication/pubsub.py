"""发布-订阅系统模块，实现 Agent 间基于主题的消息传递。"""

import fnmatch
import threading
from typing import Any, Callable, Dict, List, Optional

from src.communication.message import AgentMessage


class PubSubBus:
    """发布-订阅总线类，实现基于主题的消息传递系统。
    
    支持通配符订阅和异步发布，允许多个 Agent 订阅感兴趣的主题并接收相关消息。
    """

    def __init__(self):
        """初始化发布-订阅总线。"""
        self._subscribers: Dict[str, List[Callable]] = {}
        self._lock = threading.Lock()

    def subscribe(self, topic: str, callback: Callable[[str, AgentMessage], None]) -> None:
        """订阅指定主题。
        
        Args:
            topic: 要订阅的主题，支持通配符 '*'（如 'signal.*'）
            callback: 接收到消息时的回调函数，签名应为:
                     callback(topic: str, message: AgentMessage) -> None
        """
        with self._lock:
            if topic not in self._subscribers:
                self._subscribers[topic] = []
            if callback not in self._subscribers[topic]:
                self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callable[[str, AgentMessage], None]) -> None:
        """取消订阅指定主题。
        
        Args:
            topic: 要取消订阅的主题
            callback: 要取消的回调函数
        """
        with self._lock:
            if topic in self._subscribers and callback in self._subscribers[topic]:
                self._subscribers[topic].remove(callback)

    def publish(self, topic: str, message: AgentMessage) -> None:
        """同步发布消息到指定主题。
        
        Args:
            topic: 发布的主题
            message: 要发布的消息对象
        """
        matched_callbacks = []
        
        with self._lock:
            # 查找所有匹配的订阅者
            for subscribed_topic, callbacks in self._subscribers.items():
                if self._match_topic(topic, subscribed_topic):
                    matched_callbacks.extend(callbacks)
        
        # 在锁外执行回调，避免死锁
        for callback in matched_callbacks:
            try:
                callback(topic, message)
            except Exception as e:
                # 防止回调异常影响其他订阅者
                pass

    def publish_async(self, topic: str, message: AgentMessage) -> None:
        """异步发布消息到指定主题。
        
        Args:
            topic: 发布的主题
            message: 要发布的消息对象
        """
        thread = threading.Thread(target=self.publish, args=(topic, message))
        thread.daemon = True
        thread.start()

    def _match_topic(self, published_topic: str, subscribed_topic: str) -> bool:
        """检查发布主题是否匹配订阅主题（支持通配符）。
        
        Args:
            published_topic: 实际发布的主题
            subscribed_topic: 订阅的主题（可能包含通配符）
            
        Returns:
            如果匹配则返回 True，否则返回 False
        """
        # 使用 fnmatch 进行通配符匹配
        return fnmatch.fnmatch(published_topic, subscribed_topic)

    def get_subscribers_count(self, topic: str) -> int:
        """获取指定主题的订阅者数量。
        
        Args:
            topic: 主题名称
            
        Returns:
            订阅者数量
        """
        with self._lock:
            if topic in self._subscribers:
                return len(self._subscribers[topic])
            return 0

    def get_all_topics(self) -> List[str]:
        """获取所有已注册的主题列表。
        
        Returns:
            主题名称列表
        """
        with self._lock:
            return list(self._subscribers.keys())

    def clear_topic(self, topic: str) -> None:
        """清空指定主题的所有订阅者。
        
        Args:
            topic: 主题名称
        """
        with self._lock:
            if topic in self._subscribers:
                self._subscribers[topic] = []

    def clear_all(self) -> None:
        """清空所有主题和订阅者。"""
        with self._lock:
            self._subscribers = {}
