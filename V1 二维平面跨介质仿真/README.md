# Chat History 版二维无人机仿真 README

本文档用于让新的 Codex/Chat 线程快速理解当前项目状态、文件位置、已完成工作和后续运行方式。

## 1. 项目目标

当前目标是在不修改原仓库脚本的前提下，基于原始 `uav_llm_sim.py` 新建一个独立版本，用于测试“同一轮仿真内的 LLM 短期上下文记忆”。

新版本采用 Ollama `/api/chat` 接口的 `messages` 历史数组机制，而不是 `/api/generate` 的 `context` token 机制。也就是说：

- 仿真启动时先发送 warmup 手册，作为第一条真实 user message。
- Ollama 回复 warmup 后，脚本把 user/assistant 两条消息保存在本轮 `chat_history` 中。
- 后续每次 LLM 决策时，都把完整 `messages` 历史发送给 Ollama。
- 每次收到 LLM 回复后，再把本次 user prompt 和 assistant response 追加到历史里。
- 这样模拟 Ollama Desktop 中同一条 Chat 的短期上下文效果。

## 2. 目录结构

项目目录：

```text
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真
```

当前结构：

```text
V1 二维平面跨介质仿真
├─ 源码
│  ├─ uav_llm_sim_chat_history.py
│  ├─ llm_commander_warmup.md
│  └─ src
│     └─ core
│        └─ potential_field.py
└─ 输出结果
   ├─ uav_llm_sim_data_时间戳.csv
   ├─ uav_llm_sim_llm_io_时间戳.md
   ├─ uav_llm_sim_gpu_时间戳.mp4
   └─ uav_llm_sim_gpu_时间戳.gif
```

说明：

- `源码`：独立源码目录，包含脚本和必要依赖。
- `输出结果`：所有运行输出目录，文件名都带运行时间戳，避免覆盖。
- 新版本不生成 JSONL 文件。

## 3. 主脚本入口

主脚本：

```text
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\源码\uav_llm_sim_chat_history.py
```

模型配置在脚本顶部，只需要改这一行即可切换本地模型：

```python
LOCAL_LLM_MODEL = 'qwen2.5:7b'
```

当前默认使用：

```text
qwen2.5:7b
```

## 4. 已完成的关键修改

### 4.1 Chat History 上下文机制

脚本中新增了 `ChatHistoryState`，用于维护本轮仿真的消息历史。

每轮仿真启动后：

1. 发送 `llm_commander_warmup.md` 内容给 Ollama。
2. 把 warmup user message 和 assistant response 保存到 `messages`。
3. 后续每次 LLM 决策都发送完整历史。
4. 每次 LLM 回复后追加到同一个历史数组。

这部分是当前脚本和原始 `uav_llm_sim.py` 最重要的区别。

### 4.2 固定目标移动方向

原始版本中目标初始移动方向由随机数生成，不同运行可能不同。

新版本固定为：

```python
FIXED_TARGET_ANGLES_DEG = [-142.937593, -144.712747, -158.512458, -154.101149, 3.565970, 21.765235]
```

这用于提升可复现性，方便比较不同 LLM 或不同提示词下的动画结果。

### 4.3 固定 LLM 命令生效延迟

当前仿真步长：

```python
DT = 0.05
```

LLM 命令固定延迟 4 秒生效：

```python
LLM_FIXED_APPLY_DELAY_SECONDS = 4.0
LLM_FIXED_APPLY_DELAY_STEPS = 80
```

公式：

```text
4.0 / 0.05 = 80 steps
```

实际逻辑：

```text
apply_step = call_step + 80
```

脚本仍会记录 LLM 真实响应耗时 `elapsed_s`，但不再用真实耗时决定生效步数。

### 4.4 Markdown 对照文档

新版本只生成 Markdown 作为 LLM 输入输出对照记录，不再生成 JSONL。

Markdown 记录内容包括：

- 本次运行模型。
- 运行时间戳。
- warmup 是否发送成功。
- warmup 原始回复。
- 每次 LLM 调用的仿真状态输入。
- 每次真实发送给 LLM 的 chat messages 上下文。
- LLM 原始回复。
- 解析后的 command。
- 命令执行结果。
- 固定延迟步数和 apply step。

注意：Markdown 中不会展开 warmup 的长文本。它会用下面的占位表示：

```text
[warmup manual omitted in Markdown; the real request includes it]
```

这表示真实请求中确实包含 warmup，只是为了文档可读性没有展开。

### 4.5 LLM 空命令兼容

实际测试中，`qwen2.5:7b` 曾返回：

```json
{"reassignments":"no such reassignment"}
```

语义上这是“无重分配”，但类型不是期望的 list。新脚本已经做了兼容，会将这类 no-op 文本归一化为：

```json
{"reassignments":[]}
```

## 5. 运行方式

### 5.1 语法检查

```powershell
python -m py_compile "E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\源码\uav_llm_sim_chat_history.py"
```

### 5.2 只跑仿真，不导出动画

```powershell
python "E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\源码\uav_llm_sim_chat_history.py" --no-plot
```

会生成：

```text
输出结果\uav_llm_sim_data_时间戳.csv
输出结果\uav_llm_sim_llm_io_时间戳.md
```

### 5.3 默认运行并导出动画

```powershell
python "E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\源码\uav_llm_sim_chat_history.py"
```

会生成：

```text
输出结果\uav_llm_sim_data_时间戳.csv
输出结果\uav_llm_sim_llm_io_时间戳.md
输出结果\uav_llm_sim_gpu_时间戳.mp4
输出结果\uav_llm_sim_gpu_时间戳.gif
```

## 6. 当前已验证结果

已完成以下验证：

- `py_compile` 语法检查通过。
- `--no-plot` 运行成功。
- 默认导出模式运行成功。
- 已生成 CSV、Markdown、MP4、GIF。
- 输出文件全部带时间戳。
- 输出目录中 JSONL 文件数量为 0。
- Markdown 中 warmup 长文本没有展开，只显示占位。
- Markdown 中每次 LLM 调用均记录完整 chat messages 上下文。
- LLM 固定延迟记录正确：`delay_steps == 80`。
- 示例调用记录：
  - `Step 1 -> Apply Step 81`
  - `Step 801 -> Apply Step 881`
  - `Step 1601 -> Apply Step 1681`
  - `Step 2401 -> Apply Step 2481`
- 连续运行输出文件名不同，不会覆盖。
- 连续运行过程一致，说明目标移动方向已经固定。

最近一次完整默认导出生成过：

```text
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\输出结果\uav_llm_sim_gpu_20260623_110926.mp4
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\输出结果\uav_llm_sim_gpu_20260623_110926.gif
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\输出结果\uav_llm_sim_llm_io_20260623_110926.md
E:\Codex Chat\无人机集群与LLM仿真\V1 二维平面跨介质仿真\输出结果\uav_llm_sim_data_20260623_110926.csv
```

## 7. 当前观察到的模型行为

在测试中，`qwen2.5:7b` 的 LLM 决策多数返回空重分配，即：

```json
{"reassignments":[]}
```

这代表模型暂时没有主动调整无人机归属。仿真仍然可以依靠原本的控制逻辑完成目标打击。

后续如果要比较不同模型，可以只改：

```python
LOCAL_LLM_MODEL = '模型名'
```

建议重点比较：

- 不同模型是否更愿意给出有效 reassignment。
- 不同模型是否严格输出 JSON。
- chat history 是否让后续决策更连续。
- 动画结果是否出现明显差异。

## 8. 后续建议

如果新线程继续开发，优先事项建议如下：

1. 保持原仓库脚本不动，只改 E 盘新版本。
2. 若调整提示词，优先修改 `llm_commander_warmup.md` 或 `build_llm_decision_prompt()`。
3. 若要分析 LLM 决策质量，优先查看 `输出结果\uav_llm_sim_llm_io_时间戳.md`。
4. 若想让模型更积极调度，可以在 warmup 或 decision prompt 中增加更明确的重分配策略和示例。
5. 若要批量比较模型，建议保留当前固定目标方向和固定 80 步延迟，否则不同模型结果不易公平对比。

## 9. 新线程接手时的注意事项

- Ollama 需要在本机运行，默认接口为 `http://localhost:11434`。
- 当前脚本默认模型是 `qwen2.5:7b`，本地需要已经 pull 过该模型。
- PowerShell 控制台有时会把中文路径显示成乱码，但实际文件内容和路径可正常使用。
- Markdown 对照文档中的 warmup 占位不是漏发，真实请求中包含 warmup。
- 不要误以为 Markdown 没展开 warmup 就代表上下文没进入模型。
- 新版本不输出 JSONL，这是设计要求。
