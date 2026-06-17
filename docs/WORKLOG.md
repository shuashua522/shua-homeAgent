# WORKLOG

## 2026-06-17

- 初始化项目工作记录文件。
- 准备验证 `mygac` 提供方下的 `gpt-5.4` 是否可以在当前项目中跑通单个智能家居测试用例。
- 检查到默认 Python 环境缺少 `langchain`，切换到项目环境 `mySmart_env`。
- 补装 `sentence-transformers`，并完成 `all-MiniLM-L6-v2` 嵌入模型下载，打通向量检索初始化链路。
- 修复 `gpt-5.4` 的模型兼容性问题：
  - `fact_memory.py` 中为 `gpt-5.4` 复用 `gpt-5-mini` 的 `home_layout` 和 `general_preferences`。
  - `sage/smart/memory_with_Profile.py` 中为 `gpt-5.4` 复用 `gpt-5-mini` 的 `preferences`，避免测试入口导入阶段报错。
  - `common/get_llm.py` 中针对 `mygac` 的 `codex/v1` 端点启用 `responses API` 调用模式，解决 `chat.completions` 请求体不兼容的问题。
- 实际跑通单用例：
  - 用例编号：25
  - 用例内容：`Turn off the living room light, but keep the gateway light on.`
  - 模型：`mygac / gpt-5.4`
  - 结果：`ok = true`
  - 最终输出：`任务已完成：客厅灯已关闭，网关灯保持开启。`
- 清理本次验证产生的运行产物，并补充 `.gitignore`：
  - 忽略 `__pycache__`、`.pyc`、`.DS_Store`、本地 `.idea` 状态文件。
  - 忽略测试日志目录、Chroma 向量库目录和 `dialogue_records.txt`。
  - 恢复 `method_call_status.json` 到默认空状态。
- 复制当前 Conda 环境：
  - 从 `mySmart_env` 克隆出新环境 `shuaSmartHome_env`。
  - 校验新环境可正常导入 `langchain` 和 `sentence_transformers`。
  - 刷新 `environment.yml` 为 `shuaSmartHome_env` 的实际导出结果，并移除机器相关的 `prefix`。
- 开始确认 `CASES` 投稿归档分支范围：
  - 当前分支为 `master`，相对 `origin/master` 超前 3 个提交，远程已配置可直接推送。
  - 当前未提交内容只剩：
    - `.idea/smartHomeAgent.iml`：仅 Python SDK 名从 `mySmart_env` 变为 `shuaSmartHome_env`。
    - `AGENTS.md`：项目协作约定文件。
    - `项目记忆实现分析.md`：项目记忆机制分析文档。
  - 初步判断：`.idea` 更像本地开发环境文件，不建议放入 `CASES` 归档；两个文档是否归档取决于你是否希望把“项目说明/协作约定”也作为旧版本的一部分保留。
- 确认归档策略：
  - `CASES` 归档分支只额外纳入 `项目记忆实现分析.md`。
  - `.idea/smartHomeAgent.iml` 和 `AGENTS.md` 不进入归档分支。
