# 当前工程飞书 Codex `/guide` 机器人设计

## 1. 目标

为当前工程创建一个独立的飞书 PersonalAgent 机器人，使用户能够从飞书调用本地 Codex，并使用已经验证的 `/guide` 能力。

已确认信息：

- 飞书机器人显示名称：`无人机集群仿真助手`
- 本地 Bridge profile：`uav-llm-sim-guide`
- 绑定工程目录：`C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真`
- 注册方式：二维码注册一个仅供本工程使用的新飞书应用

## 2. 技术边界

- 只使用支持 `/guide` 的 Bridge：`E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js`。
- 使用 Node.js：`C:\Program Files\nodejs\node.exe`。
- 不使用或修改全局 `lark-channel-bridge 0.5.5`，也不在失败后回退到该版本。
- 本工程使用独立飞书应用、profile、Bridge 进程、workspace、会话、附件和日志。
- 不修改当前仿真代码，不覆盖、删除或复用已有 Bridge profile。
- Bridge 负责应用凭据的获取、保存、加密和读取；不另建凭据管理流程。

## 3. 创建流程

1. 再次确认 `uav-llm-sim-guide` 不存在。
2. 通过 Bridge 自带的 `profile create` 流程创建 profile，并把 workspace 固定为当前工程绝对路径。
3. Bridge 显示二维码或授权提示时暂停，由用户完成扫码、登录或授权。
4. 成功后，在桌面创建自包含启动器：
   `C:\Users\64183\Desktop\启动-无人机集群与LLM仿真-飞书机器人.cmd`。
5. 启动器以可见终端运行独立 profile；关闭终端或按 `Ctrl+C` 即停止通道，不配置隐藏运行和开机自启。

## 4. 启动器行为

启动器固定设置 `LARK_CHANNEL_HOME=C:\Users\64183\.lark-channel`，并使用上述 Node.js 与 `/guide` Bridge 运行 `uav-llm-sim-guide`。Bridge 退出后，终端显示退出码并等待用户按键关闭，以便保留诊断信息。

## 5. 异常处理

- profile 同名：立即停止，请用户更换名称；不覆盖、不删除。
- `/guide` Bridge 缺失或启动失败：停止并报告；不回退到全局原版。
- Node.js、Codex 登录、二维码注册或飞书授权不可用：保留当前状态，报告明确阻塞；不修改无关环境配置。
- 创建中途失败：不自动清理已有状态，先根据可见输出诊断。
- 桌面启动器同名：不覆盖，先征求用户决定。

## 6. 验收标准

- `uav-llm-sim-guide` profile 创建成功，workspace 指向当前工程绝对路径。
- 桌面启动器存在，内容仅引用已确认的绝对路径和 profile。
- 启动器能打开可见 Bridge 终端并保持运行。
- 用户在飞书中自行发送第一条消息进行验收；助手不代发消息。
- 若首次聊天失败，依据可见终端输出继续诊断。

## 7. 不在本次范围内

- 修改仿真代码或 LLM 提示词。
- 改写 Bridge 或实现多机器人隔离机制。
- 配置开机自启、隐藏运行或系统服务。
- 自动操作用户的飞书客户端发送验收消息。
