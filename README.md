# Doc QA Agent — 智能文档问答系统

面向中文技术标准文档（GB/T 标准）的双模式 RAG（检索增强生成）系统。将简单查询路由到快速流水线，将复杂查询路由到 ReAct 智能体推理循环。

## 架构

```
用户查询 → 查询路由器 → 快速路径（流水线 RAG） / 深度路径（ReAct 智能体）
                                    ↓                        ↓
                              检索 → 生成               工具注册表 → 多步
                              → 自检                    推理 → 自检
                                    ↓                        ↓
                              问答响应                问答响应
```

### 核心组件

- **摄入流水线** — PDF 类型检测、文本/表格提取、OCR（扫描版 PDF）、按条款分块并保留父子层级关系、Chroma 向量索引 + BM25 索引
- **检索流水线** — 混合检索（稠密向量 + BM25）、RRF 融合、查询扩展、基于反射的查询重写
- **生成模块** — 基于 LLM 的答案生成，包含结构化引用和置信度评分
- **自检模块** — 三层流水线：规则检查 → LLM 忠实度检查 → 综合判定
- **智能体层** — 查询路由器（基于规则 + 可选 LLM）、ReAct 推理循环、工具注册表、智能体内存（证据池与 token 预算）、生产级安全防护、回溯机制
- **领域适配器** — 支持多领域扩展的抽象适配器（查询预处理、答案后处理、拒绝建议）

## 环境搭建

### 前置条件

- Python 3.12+
- 所选模型提供商的 API 密钥（例如 [SiliconFlow](https://cloud.siliconflow.cn)、[OpenAI](https://platform.openai.com)）

### 安装

```bash
pip install -r requirements.txt
```

### 配置

1. 复制环境模板并填写你的配置：

```bash
cp .env.example .env
# 编辑 .env，填入你的 API 密钥和模型选择
```

2. 或者直接导出环境变量：

```bash
# 所有组件共用同一个提供商
export API_KEY=sk-xxx
export BASE_URL=https://api.siliconflow.cn/v1

# 或者为每个组件独立配置
export LLM_MODEL=Qwen/Qwen3.5-4B
export LLM_API_KEY=sk-xxx
export LLM_BASE_URL=https://api.siliconflow.cn/v1
export EMBEDDING_MODEL=BAAI/bge-m3
export EMBEDDING_API_KEY=sk-xxx
export EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
```

### 环境变量说明

每个组件都有各自的 `MODEL`、`API_KEY` 和 `BASE_URL`。可以独立设置以使用不同提供商，也可以在各组件使用同一提供商时，通过共享的 `API_KEY` / `BASE_URL` 作为便捷回退。

| 组件 | 模型环境变量 | API 密钥环境变量 | 基础 URL 环境变量 |
| --- | --- | --- | --- |
| LLM | `LLM_MODEL` | `LLM_API_KEY` | `LLM_BASE_URL` |
| Embedding | `EMBEDDING_MODEL` | `EMBEDDING_API_KEY` | `EMBEDDING_BASE_URL` |
| Reranker | `RERANKER_MODEL` | `RERANKER_API_KEY` | `RERANKER_BASE_URL` |
| OCR Vision | `OCR_MODEL` | `OCR_API_KEY` | `OCR_BASE_URL` |

每个 `*_API_KEY` 在未设置时会回退到 `API_KEY`。每个 `*_BASE_URL` 在未设置时会回退到 `BASE_URL`。

**SiliconFlow** 用户：四个组件共用同一个密钥。将所有 `*_API_KEY` 设为相同值（或只设置一次 `API_KEY`，其余自动回退）。

`config.yaml` 包含非敏感配置（阈值、超时时间、分块大小等），可根据需要自行调整。

### 默认模型（SiliconFlow）

| 组件 | 模型 | 提供商 |
| --- | --- | --- |
| LLM | Qwen/Qwen3.5-4B | SiliconFlow |
| Embedding | BAAI/bge-m3 | SiliconFlow |
| Reranker | BAAI/bge-reranker-v2-m3 | SiliconFlow |
| OCR Vision | Qwen/Qwen3-VL-8B-Instruct | SiliconFlow |

## 使用方式

### 启动应用

```bash
python main.py
```

启动后将自动执行：

1. 运行前置检查（API 密钥、网络连接）
2. 如需则从示例 PDF 自动构建检索索引
3. 在 8000 端口启动 FastAPI，在 7860 端口启动 Gradio UI

### API 接口

**POST /api/query** — 针对文档提问

```bash
curl -X POST "http://localhost:8000/api/query" \
  -d "question=键的尺寸公差应符合哪个标准？"
```

参数说明：

- `question` — 查询文本
- `pdf_path` — 可选，指定其他 PDF 文件路径
- `force_deep` — 强制走深度路径路由

**GET /api/health** — 健康检查，包含索引状态

**POST /api/ingest** — 摄入新的 PDF 文件并构建索引

**GET /api/index_status** — 查询当前索引状态（PDF 路径、页数、分块数、是否扫描件）

**POST /api/clear_index** — 清除当前索引

### Gradio 界面

在浏览器中打开 [http://localhost:7860](http://localhost:7860) 即可使用交互式 Web 界面。界面提供：

- **文档管理** — 上传 PDF、查看导入信息、清除索引
- **问题输入框**及示例查询按钮
- **答案展示** — 含置信度、充分性、路由路径、检查状态、延迟等元数据
- **引用面板** — 展示前几条引用，包含页码和条款编号
- **可折叠的智能体追踪面板** — 展示深度路径查询的推理步骤

## 评估

使用 7 道标准评估题运行评估脚本：

```bash
API_KEY=sk-xxx python3 scripts/eval.py
```

评估数据集（`tests/eval_dataset.json`）覆盖：

- 文本精确匹配查询
- 表格查询
- 跨页综合查询
- 元数据查询
- 不可回答问题（拒绝测试）
- 模糊查询
- OCR 容错

计算指标：页面命中率、拒绝准确率、平均延迟、路由准确率。

## 测试

```bash
python3 -m pytest tests/ -v
```

单元测试覆盖：

- **PDF 检测** — 类型检测与文本提取
- **文档分块** — 条款拆分、父子层级关系、表格处理
- **混合检索** — RRF 融合评分、向量 + BM25 集成
- **查询路由** — 模式匹配、优先级路由
- **规则检查** — 5 项规则检查
- **自检流水线** — 三层检查编排
- **安全防护** — 迭代上限、超时、重复动作检测、预算控制
- **E2E 流水线** — 端到端集成测试

## 数据目录

- `data/index/` — Chroma 向量存储、BM25 索引及元数据
- `data/samples/` — 示例文档

索引在首次启动时从示例 PDF 自动构建。删除 `data/index/metadata.json` 即可触发重新构建。

## 已知限制

- 仅支持单文档（不支持多文档索引）
- 无多轮对话记忆
- 无交叉编码器重排序（仅使用 RRF 融合）
- 默认仅使用规则路由（可通过配置启用 LLM 路由）
- OCR 依赖于所配置的视觉 API 提供商的可用性
- 无查询缓存或追踪回放功能

## 项目结构

```
docu-resolve-demo/
├── config.yaml              # 应用配置
├── main.py                  # 入口：前置检查、FastAPI + Gradio 启动
├── requirements.txt         # Python 依赖
├── .env.example             # 环境变量模板
├── scripts/
│   ├── eval.py              # 评估脚本
│   ├── demo.py              # 演示运行器
│   ├── find_best_questions.py  # 题目评分工具
│   ├── gen_html_reports.py  # HTML 报告生成
│   ├── gen_word_report.py   # Word 报告生成
│   ├── benchmark_ingest.py  # 摄入性能基准
│   └── diag_vector.py       # 向量存储诊断
├── src/
│   ├── api.py               # FastAPI REST 接口
│   ├── ui.py                # Gradio Web 界面
│   ├── common/              # 配置、LLM 客户端、日志、数据模型、计时
│   ├── ingestion/           # PDF 检测、提取、OCR、分块、索引构建
│   │   ├── pdf_detector.py  # PDF 类型检测（扫描件 vs 可搜索）
│   │   ├── extractor.py     # 文本与表格提取
│   │   ├── ocr.py           # 扫描版 PDF OCR
│   │   ├── ocr_corrector.py # OCR 结果校正
│   │   ├── table_extractor.py # 表格结构提取
│   │   ├── chunker.py       # 按条款分块，保留父子层级
│   │   └── index_builder.py # 向量 + BM25 索引构建
│   ├── retrieval/           # 向量存储、BM25、混合检索、查询扩展、反射
│   │   ├── vector_store.py  # Chroma 向量存储
│   │   ├── bm25_search.py   # BM25 关键词索引
│   │   ├── hybrid_retriever.py # RRF 融合检索
│   │   ├── query_expander.py  # 查询扩展（HyDE）
│   │   └── reflection.py    # 基于反射的查询重写
│   ├── generation/          # 带引用的答案生成
│   │   ├── answer_generator.py  # LLM 答案生成
│   │   ├── context_builder.py   # 从分块组装上下文
│   │   └── prompt_templates.py  # Prompt 模板
│   ├── self_check/          # 三层自检流水线
│   │   ├── rule_checker.py  # 基于规则的校验
│   │   ├── faithfulness.py  # LLM 忠实度检查
│   │   └── check_pipeline.py # 流水线编排
│   └── agent/               # 路由器、ReAct 智能体、工具、防护、内存
│       ├── query_router.py  # 查询路由（规则 + LLM）
│       ├── react_agent.py   # ReAct 推理循环
│       ├── pipeline_runner.py # 快速路径流水线执行器
│       ├── tool_registry.py # 智能体工具注册
│       ├── guardrail.py     # 生产级安全防护
│       ├── agent_memory.py  # 证据池、token 预算、策略去重
│       ├── backtrack.py     # 回溯机制
│       └── domain_adapter.py # 多领域抽象适配器
└── tests/                   # 单元测试与评估数据集
    ├── test_pdf_detector.py
    ├── test_chunker.py
    ├── test_hybrid_retriever.py
    ├── test_query_router.py
    ├── test_rule_checker.py
    ├── test_self_check_pipeline.py
    ├── test_guardrail.py
    ├── test_e2e_pipeline.py
    └── eval_dataset.json
```
