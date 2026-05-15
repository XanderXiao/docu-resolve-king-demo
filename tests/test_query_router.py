"""查询路由逻辑测试。"""

import pytest

from src.common.config import AppConfig
from src.common.models import RouteDecision
from src.agent.query_router import QueryRouter


def _make_config(**kwargs) -> AppConfig:
    base = {
        "agent_rule_only": True,
        "agent_default_path": "fast",
    }
    base.update(kwargs)
    return AppConfig(**base)


class TestFastPatterns:
    """匹配快速模式的查询应路由到快速路径。"""

    def test_standard_number_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("这个标准的编号是什么？")
        assert result.path == "fast"
        assert "标准号" in result.reason or "快速模式" in result.reason

    def test_definition_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("键槽的定义是什么？")
        assert result.path == "fast"

    def test_gbt_reference(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("GBT 1568-2008 规定了什么？")
        assert result.path == "fast"


class TestComplexPatterns:
    """匹配复杂模式的查询应路由到深度路径。"""

    def test_enumeration_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("键的技术要求有哪些？")
        assert result.path == "deep"

    def test_comparison_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("平键和半圆键有什么区别？")
        assert result.path == "deep"

    def test_why_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("为什么键槽宽度需要公差？")
        assert result.path == "deep"

    def test_multi_part_query(self):
        config = _make_config()
        router = QueryRouter(config)
        result = router.route("检验包括哪些项目和标准以及流程？")
        assert result.path == "deep"


class TestDefaultPath:
    """无匹配模式时，使用默认路径。"""

    def test_no_match_defaults_to_fast(self):
        config = _make_config(agent_default_path="fast")
        router = QueryRouter(config)
        result = router.route("请帮我查一下相关内容")
        assert result.path == "fast"
        assert result.confidence == 0.5

    def test_no_match_defaults_to_configured_path(self):
        config = _make_config(agent_default_path="deep")
        router = QueryRouter(config)
        result = router.route("请帮我查一下相关内容")
        assert result.path == "deep"


class TestRoutingPriority:
    """复杂模式优先于快速模式。"""

    def test_complex_takes_priority(self):
        """同时匹配两种模式的查询应走深度路径。"""
        config = _make_config()
        router = QueryRouter(config)
        # 此查询同时匹配 GBT（快速）和 有哪些（复杂）
        result = router.route("GBT 1568 有哪些技术要求？")
        assert result.path == "deep"
