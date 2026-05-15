"""基于领域词典和 LLM 的 OCR 纠错。"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# GB/T 标准领域术语表，用于 OCR 纠错
DOMAIN_TERMS = {
    # 常见 OCR 错误 → 正确术语
    "公羞": "公差",
    "形位公羞": "形位公差",
    "粗造度": "粗糙度",
    "粗糗度": "粗糙度",
    "键槽宽度": "键槽宽度",
    "健": "键",
    "技木条件": "技术条件",
    "技木": "技术",
    "材抖": "材料",
    "表画": "表面",
    "标记": "标记",
    "尺于": "尺寸",
    "尺す": "尺寸",
    "偏差": "偏差",
    "容差": "容差",
    "硬度": "硬度",
    "配合": "配合",
}


class OCRCorrector:
    """基于领域词典和上下文对 OCR 结果进行纠错。

    主要方式：基于词典的术语替换。
    LLM 纠错：预留接口，待后续实现。
    """

    def __init__(self, custom_terms: dict[str, str] | None = None):
        self.terms = dict(DOMAIN_TERMS)
        if custom_terms:
            self.terms.update(custom_terms)

    def correct(self, text: str) -> tuple[str, list[str]]:
        """对 OCR 文本执行基于词典的纠错。

        返回 (纠错后的文本, 纠错列表)。
        """
        corrected = text
        corrections: list[str] = []

        for wrong, right in self.terms.items():
            count = corrected.count(wrong)
            if count > 0:
                corrected = corrected.replace(wrong, right)
                corrections.append(f"'{wrong}' → '{right}' ({count}x)")

        return corrected, corrections

    def correct_batch(self, texts: list[str]) -> list[tuple[str, list[str]]]:
        """批量纠错文本。"""
        return [self.correct(t) for t in texts]

    def llm_correct(self, text: str, context: str = "") -> str:
        """基于 LLM 的纠错（预留接口）。

        生产环境中，此处应调用 LLM，传入 OCR 文本和上下文，
        以修复低置信度的识别结果。
        """
        # 降级为词典纠错
        corrected, _ = self.correct(text)
        return corrected
