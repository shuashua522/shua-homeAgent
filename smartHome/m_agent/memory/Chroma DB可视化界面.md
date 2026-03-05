## Chroma 官方自带 Web UI（最强、最稳、首选）

Chroma 从 **0.4.x 版本开始内置可视化面板**，Chrome 直接打开就能用。

### 启动方式

> 注意：因为 Chroma 是通过 conda 安装的，它的依赖和可执行文件都被隔离在对应的 conda 虚拟环境中，所以必须先**激活这个 conda 环境**，才能正常运行 Chroma 相关命令

1. 用命令行启动 Chroma 服务时，**加 `--ui`**：

```bash
chroma run --path ./your_chroma_db --host 0.0.0.0 --port 8000 --ui
```

比如

```bash
chroma run --path ./uniapi_gpt-5-mini_chroma_text_db --host 0.0.0.0 --port 8000 --ui
```



1. 打开 Chrome，访问：

plaintext











```
http://localhost:8000
```

就能看到官方可视化面板。

## 能做什么

- 查看所有 **Collection**
- 查看每条数据的 **embedding 向量、文本、metadata**
- 搜索、过滤、删除数据
- 直接执行查询（query）看召回结果