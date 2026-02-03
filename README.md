# my-langgraph-app

基于 LangGraph 实现的 **Plan-Execute-Replan** 智能代理系统 - 个人学习项目

## 项目简介

本项目是一个个人学习项目，实现了经典的 **Plan-Execute-Replan** 架构模式。该架构通过三个核心节点协同工作：

1. **Planner（规划器）**：将用户目标分解为多个可执行步骤
2. **Executor（执行器）**：逐步执行任务并调用工具
3. **Replanner（重规划器）**：评估执行结果，决定是否继续执行或返回最终答案

这种模式特别适合处理需要多步推理和工具调用的复杂任务。

## 系统架构

![系统架构图](static/sturcture.png)

工作流程：

```
用户输入 → Planner（制定计划）→ Executor（执行步骤）→ Replanner（评估&决策）
                                        ↑                              ↓
                                        └──── 继续执行 ←─────┘  完成 → 输出结果
```

## 核心特性

- ✅ **动态规划**：自动将复杂任务分解为可执行的步骤序列
- ✅ **工具集成**：内置计算器工具（加减乘除）
- ✅ **智能重规划**：根据执行结果动态调整计划，适应变化
- ✅ **状态管理**：使用 StateGraph 管理完整的执行上下文和历史
- ✅ **本地部署**：使用 Ollama 运行本地 Qwen 模型（qwen2.5:7b 和 qwen2.5:14b）
- ✅ **结构化输出**：使用 Pydantic 模型确保输出格式一致性

## 技术栈

- **LangGraph**: AI 工作流编排框架
- **LangChain**: LLM 应用开发框架
- **Ollama**: 本地 LLM 运行时
- **Qwen 2.5**: 通义千问大语言模型（7B 和 14B 版本）
- **Python 3.10+**: 主要开发语言
- **Conda**: 环境管理工具
- **Pydantic**: 数据验证和结构化输出

## 项目结构

```
my-langgraph-app/
├── src/
│   └── agent/
│       ├── graph.py          # 核心图定义（Plan-Execute-Replan 逻辑）
│       └── __init__.py
├── tests/
│   ├── integration_tests/    # 集成测试
│   └── unit_tests/           # 单元测试
├── static/
│   └── sturcture.png         # 系统架构图
├── cache/                    # 缓存目录
├── langgraph.json            # LangGraph 配置
├── pyproject.toml            # Python 项目配置
├── requirements.txt          # Python 依赖清单（已导出）
├── .env.example              # 环境变量示例
├── .env.local                # 本地环境变量（不提交到 Git）
└── README.md                 # 项目说明
```

## 快速开始

### 环境要求

- **Anaconda** 或 **Miniconda**
- **Python 3.10+**
- **Ollama**（用于运行本地模型）
- 确保 Ollama 服务运行在 `http://192.168.1.52:11434`（或修改配置）

### 1. 安装 Ollama 和模型

```bash
# 安装 Ollama（如未安装）
# 访问 https://ollama.ai/ 下载安装

# 拉取所需模型
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5:14b-instruct
```

### 2. 创建 Conda 环境

```bash
# 创建新的 conda 环境
conda create -n langgraph-app python=3.11

# 激活环境
conda activate langgraph-app
```

### 3. 安装依赖

```bash
# 使用已导出的 requirements.txt 安装所有依赖
pip install -r requirements.txt
```

### 4. 配置环境变量

创建 `.env.local` 文件（或修改 `.env.example`）：

```env
# Ollama 配置（如果使用默认本地地址可省略）
OLLAMA_BASE_URL=http://192.168.1.52:11434

# 如果使用其他 API（可选）
# OPENAI_API_KEY=your_api_key_here
# ANTHROPIC_API_KEY=your_api_key_here
```

### 5. 运行项目

```bash
# 确保已激活 conda 环境
conda activate langgraph-app

# 启动 Ollama 服务（如未启动）
# ollama serve

# 使用 LangGraph 开发模式运行和测试
langgraph dev
```

访问 http://localhost:2024 打开 LangGraph Studio 进行可视化交互和测试。

## 代码详解

### 核心节点

#### 1. Planner（规划器）

```python
async def plan_step(state: AllState):
    # 使用大模型（qwen2.5:14b）分析任务，生成步骤列表
    planner = llm.with_structured_output(Plan)
    # 返回结构化的计划步骤
```

#### 2. Executor（执行器）

```python
async def execute_step(state: AllState):
    # 取出计划中的第一个步骤
    task = plan[0]
    # 使用小模型（qwen2.5:7b）+ 工具执行任务
    agent_response = await agent.ainvoke(...)
    # 记录执行历史
```

#### 3. Replanner（重规划器）

```python
async def replan_step(state: AllState):
    # 评估当前执行结果
    replanner = llm.with_structured_output(Act)
    # 决策：返回 Response（完成） 或 Plan（继续）
```

### 工具定义

```python
@tool("calculator", args_schema=CalculatorInput)
def calculator(op: str, a: float, b: float) -> float:
    """执行基本算术运算：加减乘除"""
    # 工具实现逻辑
```

### 状态管理

```python
class AllState(AgentState):
    input: str              # 用户输入
    plan: list[str]         # 当前计划
    past_steps: list        # 历史执行记录
    response: str           # 最终响应
```

## 使用示例

```python
from agent import graph

# 示例：多步计算
result = await graph.ainvoke({
    "input": "计算 (15 + 27) * 3 - 10 的结果"
})
print(result["response"])
```

## 修改配置

在 `graph.py` 中可以修改：

```python
# 修改模型
llm = init_chat_model(
    model="qwen2.5:14b-instruct",
    model_provider="ollama",
    base_url="http://192.168.1.52:11434",  # 修改为你的 Ollama 地址
    temperature=0.0,
)
```

## 主要依赖说明

- `langgraph`: 工作流编排核心
- `langchain`: LLM 应用开发框架
- `pydantic`: 数据验证和结构化输出
- `python-dotenv`: 环境变量管理

完整依赖列表见 [requirements.txt](requirements.txt)

## 测试和调试

```bash
# 启动 LangGraph 开发服务器
langgraph dev
```

然后在浏览器中访问 http://localhost:2024 使用 LangGraph Studio 进行交互式测试和调试。



## 参考资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LangChain 文档](https://python.langchain.com/)
- [Ollama 文档](https://ollama.ai/)
- [Qwen 模型](https://github.com/QwenLM/Qwen)
- [Plan-and-Execute 架构](https://langchain-ai.github.io/langgraph/concepts/agentic_concepts/#plan-and-execute)

## 实现功能

- [x] Plan-Execute-Replan 基础架构
- [x] 计算器工具（加减乘除）
- [x] 本地 Ollama 模型部署
- [x] 结构化输出（Pydantic）
- [x] 状态管理（StateGraph）
