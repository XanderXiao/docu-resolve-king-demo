"""领域适配器：多领域支持的抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.common.models import QAResponse


class DomainAdapter(ABC):
    """领域特定的查询预处理和答案后处理的抽象基类。

    支持未来扩展多领域（如法律标准、医疗指南），
    无需修改核心代理逻辑。
    """

    @abstractmethod
    def preprocess_query(self, query: str) -> str:
        """对特定领域进行用户查询预处理。

        可添加领域上下文、规范化术语或展开缩写。
        """

    @abstractmethod
    def postprocess_answer(self, response: QAResponse) -> QAResponse:
        """对特定领域进行 QA 响应后处理。

        可格式化引用、添加领域说明或调整置信度显示。
        """

    @abstractmethod
    def get_refuse_suggestion(self, query: str, reason: str) -> str:
        """当查询被拒绝时生成用户友好的建议。

        返回一条适合领域的消息，说明无法回答的原因
        并建议替代操作。
        """


class DefaultDomainAdapter(DomainAdapter):
    """默认适配器，对查询和答案不做任何修改直接透传。

    用于不需要特定领域适配的场景。
    """

    def preprocess_query(self, query: str) -> str:
        return query

    def postprocess_answer(self, response: QAResponse) -> QAResponse:
        return response

    def get_refuse_suggestion(self, query: str, reason: str) -> str:
        return f"抱歉，无法回答该问题。原因：{reason} 请尝试更具体的描述或参考原文档。"
