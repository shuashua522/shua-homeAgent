# HomeAgent: 基于 LLM 的 IoT 智能体系统

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
 [![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
 [![LangGraph](https://img.shields.io/badge/framework-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)

Shua-HomeAgent 是一个面向智能家居（IoT）场景的智能体（Agent）系统。它旨在解决现有智能家居系统中存在的指令模糊、设备异构以及执行不稳定等痛点。通过结合大语言模型（LLM）、动态知识建模与反思式调度机制，本系统实现了从自然语言任务到设备级动作序列的端到端规划、执行、反馈与迭代纠错。

## 核心特性

- **⚡ 状态驱动的 Agent 架构**: 基于 **LangGraph** 搭建，将任务处理流程拆分为路由、设备选择、规划执行、结果返回等核心节点，支持重规划与迭代修正。
- **🧠 分层动态知识库**: 整合设备事实、局部上下文知识和全局环境知识，显式建模设备能力、空间位置、用户偏好和场景规则，大幅提升复杂指令下的语义补全与推理能力。
- **🔍 任务导向的迭代检索**: 引入反思节点（Reflection Node）与数据库检索节点（Database Retrieval Node），对用户查询进行需求拆解、缺口分析与多轮检索，确保知识召回的完整性与相关性。
- **🛠️ Planning + Executor 执行链路**: 实现从自然语言任务到具体设备动作序列的生成，并集成 **HomeAssistant API**，完成 Device ID 到 Entity ID 的映射、状态读取、动作执行与持续监控。
- **📊 自动化评测体系**: 在模拟环境（两卧一厅）中构建了包含 50 个任务的基准测试，覆盖灯、台灯、音箱、传感器等多种设备，采用设备状态比对和 LLM 裁判两种评估方式。

## 技术栈

- **语言**: Python
- **Agent 框架**: LangGraph
- **IoT 平台集成**: HomeAssistant (API)
- **LLM 驱动**: 基于 OpenAI 兼容接口，可接入 `GPT-5-mini`、`GPT-5.4` 等模型；当前默认配置为 `mygac / gpt-5.4`

## 开发环境

- 当前推荐的 Conda 环境名为 `shuaSmartHome_env`。
- 可使用 `conda env create -f environment.yml` 创建环境，再用 `conda activate shuaSmartHome_env` 激活。

## 系统架构

项目核心职责涵盖：

1. 设计 LangGraph 状态驱动流程。
2. 构建分层动态知识库。
3. 设计迭代检索机制（Reflection + Retrieval）。
4. 实现 Planning + Executor 链路与 HA 集成。
5. 搭建自动化评测流程。

## 性能表现

在两卧一厅模拟公寓环境下的 50 个智能家居任务基准测试中，Shua-HomeAgent 取得了显著优于基线模型的成果：

| 模型/方法                       | 任务成功率 (Success Rate) |
| ------------------------------- | ------------------------- |
| Sasha                           | 24.6%                     |
| SAGE                            | 41.3%                     |
| **Shua-HomeAgent (GPT-5-mini)** | **80.0%**                 |

消融实验结果表明：

- 引入 **动态知识模块**：可将 SAGE 成功率提升至 51.3%。
- 引入 **结构化调度机制**：可将 SAGE 成功率提升至 56.7%。
- **两者结合（本系统）**：达到最佳效果 80.0%。

## 开发约定

- 变更代码或讨论问题方案时，需同步记录到 [docs/WORKLOG.md](/Users/shua/Mysources/小论文/CASES拒稿后/论文代码/shua-homeAgent/docs/WORKLOG.md)，并按日期归档。
- 开始新一轮修改前，先检查 `git status`，避免把不同批次的改动混在一起。
- 完成项目变更后，及时更新本文档并提交对应改动。
- 本地测试会生成日志、向量库缓存和 Python 缓存文件，这些运行产物默认不纳入版本控制。
