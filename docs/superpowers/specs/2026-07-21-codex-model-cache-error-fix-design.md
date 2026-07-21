# Codex 模型缓存字段错误修复设计

## 1. 目标

消除飞书 Bridge 调用 Codex 时反复出现的以下错误，同时保持三个机器人原有的消息收发、工程目录和 `/guide` Bridge 不变：

```text
failed to load models cache: missing field `supports_reasoning_summaries`
failed to renew cache TTL: missing field `supports_reasoning_summaries`
```

## 2. 已确认事实

- 三个 Bridge profile 均固定调用 `C:\Users\64183\AppData\Roaming\npm\codex`：
  - `codex-guide-test`：使用 `/guide` Bridge。
  - `ecommerce-video`：沿用当前全局 Bridge。
  - `uav-llm-sim-guide`：使用 `/guide` Bridge。
- 当前全局 Codex CLI 为 `0.144.2`。
- npm 当前最新稳定版为 `0.144.6`；桌面应用另带 `0.145.0-alpha.18`。
- `C:\Users\64183\.codex\models_cache.json` 由 0.144.2 新近获取，但其中 8 个模型均缺少 `supports_reasoning_summaries`。
- 同类错误也出现在 `codex-guide-test`，因此问题属于共享 Codex 层，不是当前无人机工程或飞书应用配置错误。
- 用户允许三个机器人同时停机约 5–10 分钟。

## 3. 方案选择

采用“先隔离验证 0.144.6，再决定是否全局升级”的方案。

不采用：

- 直接切换桌面内置 `0.145.0-alpha.18`，因为它是测试版。
- 手工给模型缓存补字段，因为缓存可能再次刷新覆盖，且字段语义不应由本项目猜测。
- 删除模型缓存，因为当前缓存刚刚重新获取，删除后仍可能得到同样的缺字段数据。
- 在 Bridge 中过滤红色日志，因为这只会隐藏症状，不是根因修复；本 Skill 也不改写 Bridge。

## 4. 修复流程

1. 记录三个 profile 的运行状态、进程号、全局 Codex 版本，以及模型缓存文件的哈希和元数据。
2. 重新读取进程完整命令行，按每个 profile 当前既有的 Bridge 路径分别匹配 Node 进程并记录新 PID；逐个停止这些精确 PID，不沿用历史 PID、不切换 Bridge，也不删除 profile、会话、附件、日志或凭据。
3. 不安装全局包，先临时运行 `@openai/codex@0.144.6` 的 `app-server` 初始化测试，并让它读取当前 Codex 配置和模型缓存。
4. 检查完整标准错误输出：
   - 如果仍出现 `supports_reasoning_summaries` 缺失，立即停止方案，不升级全局 CLI，按原版本重新启动三个机器人。
   - 如果不再出现该错误，继续把全局 `@openai/codex` 从 0.144.2 升级到稳定版 0.144.6。
5. 验证 `codex --version` 为 0.144.6，并重新启动三个机器人，保持终端可见。
6. 用户在无人机机器人中发送一条真实测试消息；助手只读检查新日志是否满足验收标准。

## 5. 修改范围

允许的外部修改：

- 全局 npm 包 `@openai/codex`：仅在隔离测试通过后，从 0.144.2 升级到 0.144.6。
- 运行中的三个 Bridge 进程：停机并重启。
- Codex 自身在正常运行中可能更新的 `C:\Users\64183\.codex\models_cache.json`。

明确不修改：

- `E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js`
- `C:\Users\64183\.lark-channel\config.json` 中的 profile、工作目录和凭据
- 三个桌面启动器及辅助 PowerShell 脚本
- 当前工程的仿真代码、提示词和实验数据

## 6. 验收标准

- 全局 `codex --version` 输出 `codex-cli 0.144.6`。
- `codex-guide-test`、`ecommerce-video`、`uav-llm-sim-guide` 均恢复运行。
- 用户测试消息能够收到正常回复，日志包含 `run.completed` 和卡片 `final/done`。
- 从测试消息开始到任务结束，日志不再新增包含 `supports_reasoning_summaries` 的错误。
- 不把 `/guide` 发送时机竞争、线程改名超时或具体工具命令失败误判为本次缓存修复失败；这些属于独立事件，若出现则单独诊断。

## 7. 回退与停止条件

- 临时 0.144.6 初始化测试仍报相同字段错误：不执行全局升级，重新启动原有机器人。
- 全局升级失败：保留 npm 原始错误，不改其他配置；重新安装明确版本 `@openai/codex@0.144.2` 后重启机器人。
- 0.144.6 启动成功但真实消息失败：保存完整日志，回退 0.144.2，再按原启动方式恢复三个机器人。
- 任一步出现需要删除 profile、凭据、会话或修改 Bridge 源码的情况：立即停止并向用户报告，不扩大修复范围。
