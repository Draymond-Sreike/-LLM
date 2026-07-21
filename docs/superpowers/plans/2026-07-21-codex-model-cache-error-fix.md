# Codex 模型缓存字段错误修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改 Bridge、profile、凭据、启动器和工程代码的前提下，消除三个指定飞书机器人调用 Codex 时反复出现的 `supports_reasoning_summaries` 缺字段错误，并保留可验证的 0.144.2 回退路径。

**Architecture:** 先在当前工作区内预装候选版 0.144.6 和回退版 0.144.2，避免机器人停机后再等待下载；随后精确停止三个 profile 的 Bridge 进程，用候选版 `app-server` 执行只包含 `initialize` 的隔离探测。只有探测不再出现目标错误时才升级全局 Codex，最后按每个 profile 原有 Bridge 路径逐个重启，并由用户发送真实飞书消息完成日志验收。

**Tech Stack:** Windows PowerShell 5.1、Node.js 24.18.0、npm 11.16.0、`@openai/codex` 0.144.2/0.144.6、Lark Channel Bridge、JSONL 日志。

## Global Constraints

- 只处理 `codex-guide-test`、`ecommerce-video`、`uav-llm-sim-guide`；不得停止或启动 `codex` profile。
- `codex-guide-test` 与 `uav-llm-sim-guide` 保持使用 `E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js`。
- `ecommerce-video` 保持使用 `C:\Users\64183\AppData\Roaming\npm\node_modules\lark-channel-bridge\bin\lark-channel-bridge.mjs`。
- 三个 profile 继续使用 `C:\Users\64183\AppData\Roaming\npm\codex`，且继续继承 `C:\Users\64183\.codex`。
- 候选版固定为稳定版 `@openai/codex@0.144.6`；不得切换到桌面内置 `0.145.0-alpha.18`。
- 回退版固定为 `@openai/codex@0.144.2`。
- 不删除或手改 `C:\Users\64183\.codex\models_cache.json`。
- 不修改 Bridge 源码、profile、凭据、桌面启动器、辅助 PowerShell 脚本、仿真代码、提示词或实验数据。
- 实施前重新读取完整命令行并刷新 PID；任何历史 PID 都不能直接用于停机。
- 临时 npm 包只写入当前工作区下的 `output\codex-model-cache-error-fix-staging`；成功或完成回退后只清理该次生成的目录。
- 真实验收消息必须由用户在飞书中发送，助手只读检查新增日志。

---

### Task 1: 预检并在工作区内准备候选版与回退版

**Files:**
- Read: `C:\Users\64183\.lark-channel\config.json`
- Read: `C:\Users\64183\.codex\models_cache.json`
- Read: `C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\package.json`
- Create temporarily: `C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\`

**Interfaces:**
- Consumes: 已确认的三个 profile、候选版本 0.144.6、回退版本 0.144.2。
- Produces: 可执行候选二进制、已预热的 npm 缓存、基线版本／缓存哈希／实时进程映射。

- [ ] **Step 1: 验证 staging 目录尚不存在，避免覆盖未知文件**

Run:

```powershell
$workspaceRoot = (Resolve-Path 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真').Path
$stageRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot 'output\codex-model-cache-error-fix-staging'))
if (-not $stageRoot.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
  throw "staging path escaped workspace: $stageRoot"
}
if (Test-Path -LiteralPath $stageRoot) {
  throw "staging path already exists; stop instead of overwriting: $stageRoot"
}
Write-Output "STAGING_READY=$stageRoot"
```

Expected: 输出唯一的 `STAGING_READY=C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging`；若目录已存在则停止，不自动删除。

- [ ] **Step 2: 在工作区内预装候选版 0.144.6**

Run:

```powershell
$stageRoot = 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging'
$npmCache = Join-Path $stageRoot 'npm-cache'
$candidateRoot = Join-Path $stageRoot 'candidate'
& 'C:\Program Files\nodejs\npm.cmd' install --prefix $candidateRoot --cache $npmCache --no-save --no-audit --no-fund '@openai/codex@0.144.6'
if ($LASTEXITCODE -ne 0) { throw "candidate install failed with exit code $LASTEXITCODE" }
$candidate = Join-Path $candidateRoot 'node_modules\.bin\codex.cmd'
& $candidate --version
if ($LASTEXITCODE -ne 0) { throw "candidate version check failed with exit code $LASTEXITCODE" }
```

Expected: npm 成功，最后输出 `codex-cli 0.144.6`；全局 `codex` 仍为 0.144.2。

- [ ] **Step 3: 在同一工作区缓存中预装回退版 0.144.2**

Run:

```powershell
$stageRoot = 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging'
$npmCache = Join-Path $stageRoot 'npm-cache'
$rollbackRoot = Join-Path $stageRoot 'rollback'
& 'C:\Program Files\nodejs\npm.cmd' install --prefix $rollbackRoot --cache $npmCache --no-save --no-audit --no-fund '@openai/codex@0.144.2'
if ($LASTEXITCODE -ne 0) { throw "rollback package install failed with exit code $LASTEXITCODE" }
$rollback = Join-Path $rollbackRoot 'node_modules\.bin\codex.cmd'
& $rollback --version
if ($LASTEXITCODE -ne 0) { throw "rollback version check failed with exit code $LASTEXITCODE" }
```

Expected: 最后输出 `codex-cli 0.144.2`。

- [ ] **Step 4: 核对三个 profile 的非敏感运行配置**

Run:

```powershell
$config = Get-Content -LiteralPath 'C:\Users\64183\.lark-channel\config.json' -Raw -Encoding utf8 | ConvertFrom-Json
$names = @('codex-guide-test','ecommerce-video','uav-llm-sim-guide')
foreach ($name in $names) {
  $profile = $config.profiles.PSObject.Properties[$name].Value
  if (-not $profile) { throw "missing profile: $name" }
  [pscustomobject]@{
    Profile = $name
    Agent = $profile.agentKind
    Workspace = $profile.workspaces.default
    CodexBinary = $profile.codex.binaryPath
    InheritCodexHome = $profile.codex.inheritCodexHome
  }
}
```

Expected: 三行均显示 `Agent=codex`、`CodexBinary=C:\Users\64183\AppData\Roaming\npm\codex`、`InheritCodexHome=True`；工作区分别为 Bridge 测试工程、电商工程和当前无人机工程。不得输出 secret。

- [ ] **Step 5: 记录全局版本和模型缓存基线**

Run:

```powershell
& 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
if ($LASTEXITCODE -ne 0) { throw "global codex version check failed" }
$package = Get-Content -LiteralPath 'C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\package.json' -Raw -Encoding utf8 | ConvertFrom-Json
$cachePath = 'C:\Users\64183\.codex\models_cache.json'
$cacheFile = Get-Item -LiteralPath $cachePath
$cacheHash = Get-FileHash -LiteralPath $cachePath -Algorithm SHA256
$cacheJson = Get-Content -LiteralPath $cachePath -Raw -Encoding utf8 | ConvertFrom-Json
$models = @($cacheJson.models)
[pscustomobject]@{
  PackageVersion = $package.version
  CacheLength = $cacheFile.Length
  CacheLastWriteTime = $cacheFile.LastWriteTime
  CacheSha256 = $cacheHash.Hash
  ModelCount = $models.Count
  MissingFieldCount = @($models | Where-Object { -not $_.PSObject.Properties['supports_reasoning_summaries'] }).Count
} | Format-List
```

Expected: 命令与 package 均为 0.144.2，模型数为 8，缺字段数为 8。若版本或结构已变化，停止并重新评估，不继续停机。

- [ ] **Step 6: 使用完整命令行刷新三个 Bridge PID**

Run with elevated read permission:

```powershell
$targets = @(
  [pscustomobject]@{ Profile='codex-guide-test'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' },
  [pscustomobject]@{ Profile='ecommerce-video'; BridgeHint='AppData\Roaming\npm\node_modules\lark-channel-bridge\bin\lark-channel-bridge.mjs' },
  [pscustomobject]@{ Profile='uav-llm-sim-guide'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' }
)
$nodeProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' -and $_.CommandLine })
$matches = foreach ($target in $targets) {
  $profilePattern = '--profile\s+"?' + [regex]::Escape($target.Profile) + '"?'
  $items = @($nodeProcesses | Where-Object {
    $_.CommandLine -match $profilePattern -and $_.CommandLine.Replace('/','\') -like ('*' + $target.BridgeHint + '*')
  })
  if ($items.Count -ne 1) { throw "expected one process for $($target.Profile), found $($items.Count)" }
  [pscustomobject]@{ Profile=$target.Profile; ProcessId=$items[0].ProcessId; CommandLine=$items[0].CommandLine }
}
$matches | Format-List
```

Expected: 每个 profile 恰好一条实时命令行；PID 仅用于本次实施，不与历史 PID 比较。任何 profile 为 0 条或多条都必须在停机前停止流程。

### Task 2: 精确停止三个指定机器人

**Files:**
- Modify runtime state only: three validated Bridge process trees.
- Do not modify: profile、会话、附件、日志、凭据和启动器。

**Interfaces:**
- Consumes: Task 1 的 profile—Bridge 路径映射。
- Produces: 三个目标 Bridge 均停止，其他 profile 不受影响。

- [ ] **Step 1: 在同一条提权命令中重新匹配并停止精确 PID**

Run with elevated process permission:

```powershell
$targets = @(
  [pscustomobject]@{ Profile='codex-guide-test'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' },
  [pscustomobject]@{ Profile='ecommerce-video'; BridgeHint='AppData\Roaming\npm\node_modules\lark-channel-bridge\bin\lark-channel-bridge.mjs' },
  [pscustomobject]@{ Profile='uav-llm-sim-guide'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' }
)
$nodeProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' -and $_.CommandLine })
$matches = foreach ($target in $targets) {
  $profilePattern = '--profile\s+"?' + [regex]::Escape($target.Profile) + '"?'
  $items = @($nodeProcesses | Where-Object {
    $_.CommandLine -match $profilePattern -and $_.CommandLine.Replace('/','\') -like ('*' + $target.BridgeHint + '*')
  })
  if ($items.Count -ne 1) { throw "refusing to stop $($target.Profile): found $($items.Count) matches" }
  $items[0]
}
Write-Output ('OUTAGE_START=' + [DateTimeOffset]::Now.ToString('o'))
foreach ($process in $matches) {
  Write-Output "STOP_TREE profile match pid=$($process.ProcessId)"
  & "$env:SystemRoot\System32\taskkill.exe" /PID $process.ProcessId /T /F
  if ($LASTEXITCODE -ne 0) { throw "failed to stop process tree rooted at pid $($process.ProcessId)" }
}
Start-Sleep -Seconds 3
```

Expected: 只输出并停止三条刚刚重新匹配的 Bridge PID 及其子进程树；不得出现 `codex` profile。

- [ ] **Step 2: 验证三个目标进程已消失且全局版本未改变**

Run with elevated process read permission:

```powershell
$names = @('codex-guide-test','ecommerce-video','uav-llm-sim-guide')
$remaining = foreach ($process in @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' -and $_.CommandLine })) {
  foreach ($name in $names) {
    $profilePattern = '--profile\s+"?' + [regex]::Escape($name) + '"?'
    if ($process.CommandLine -match $profilePattern) { $process; break }
  }
}
if ($remaining.Count -ne 0) { $remaining | Format-List ProcessId,CommandLine; throw 'target bridge processes still running' }
$globalAppServers = @(Get-CimInstance Win32_Process | Where-Object {
  $_.Name -eq 'codex.exe' -and $_.ExecutablePath -and
  $_.ExecutablePath -like 'C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\*' -and
  $_.CommandLine -and $_.CommandLine -match '\bapp-server\b'
})
if ($globalAppServers.Count -ne 0) {
  $globalAppServers | Format-List ProcessId,ParentProcessId,ExecutablePath,CommandLine
  throw 'codex app-server processes remain; do not overwrite the global package'
}
& 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
if ($LASTEXITCODE -ne 0) { throw 'global codex check failed after stop' }
```

Expected: 没有目标 Bridge 或 Codex app-server 子进程残留，版本仍为 `codex-cli 0.144.2`。若发现归属不明的 app-server，先按原版本恢复机器人并报告，不停止该进程、不继续升级。

### Task 3: 用候选版 app-server 执行隔离门禁测试

**Files:**
- Read and possibly refresh by Codex itself: `C:\Users\64183\.codex\models_cache.json`
- Execute: `C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\candidate\node_modules\.bin\codex.cmd`

**Interfaces:**
- Consumes: 已停止的 Bridge、候选版 0.144.6、当前用户 Codex 配置与缓存。
- Produces: `PASS_CANDIDATE_PROBE` 或明确的停止／恢复分支。

- [ ] **Step 1: 发送与 Bridge 一致的 initialize 请求并捕获完整输出**

Run with permission to use the current Codex home:

```powershell
$candidate = 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\candidate\node_modules\.bin\codex.cmd'
$initialize = '{"id":1,"method":"initialize","params":{"clientInfo":{"name":"lark-channel-bridge","title":"Lark Channel Bridge","version":"0.5.5"},"capabilities":null}}'
$probeOutput = $initialize | & $candidate app-server --listen 'stdio://' 2>&1 | Out-String
$probeExit = $LASTEXITCODE
Write-Output $probeOutput
Write-Output "PROBE_EXIT=$probeExit"
if ($probeOutput -match 'supports_reasoning_summaries') { exit 42 }
if ($probeOutput -notmatch '"id"\s*:\s*1') { exit 43 }
Write-Output 'PASS_CANDIDATE_PROBE'
```

Expected: 输出包含 id=1 的初始化响应和 `PASS_CANDIDATE_PROBE`，且全文不含 `supports_reasoning_summaries`。退出码 42 表示目标错误仍存在；退出码 43 表示探测本身无有效响应。

- [ ] **Step 2: 执行门禁分支**

If Step 1 returned `PASS_CANDIDATE_PROBE`: 继续 Task 4。

If Step 1 returned 42 or 43: 不运行 Task 4，不执行任何全局升级；直接执行 Task 5，以仍为 0.144.2 的全局 CLI 恢复三个机器人，然后报告隔离测试未通过。

- [ ] **Step 3: 记录候选测试后的缓存状态，不编辑缓存**

Run:

```powershell
$cachePath = 'C:\Users\64183\.codex\models_cache.json'
$cacheFile = Get-Item -LiteralPath $cachePath
$cacheHash = Get-FileHash -LiteralPath $cachePath -Algorithm SHA256
[pscustomobject]@{
  CacheLength = $cacheFile.Length
  CacheLastWriteTime = $cacheFile.LastWriteTime
  CacheSha256 = $cacheHash.Hash
} | Format-List
```

Expected: 只记录状态；哈希允许因 Codex 正常刷新而变化，但不得由脚本修改字段或删除文件。

### Task 4: 通过门禁后升级全局 Codex，并准备自动回退

**Files:**
- Modify through npm only: `C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\`
- Modify through npm only: `C:\Users\64183\AppData\Roaming\npm\codex*`
- Read: workspace-local warmed npm cache.

**Interfaces:**
- Consumes: Task 3 的 `PASS_CANDIDATE_PROBE`。
- Produces: 已验证的全局 0.144.6；失败时恢复并验证全局 0.144.2。

- [ ] **Step 1: 从已预热缓存安装固定版本 0.144.6**

Run with permission to modify the user-global npm package:

```powershell
$npmCache = 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\npm-cache'
& 'C:\Program Files\nodejs\npm.cmd' install --global --cache $npmCache --no-audit --no-fund '@openai/codex@0.144.6'
if ($LASTEXITCODE -ne 0) { exit 44 }
```

Expected: npm 退出码 0。退出码 44 立即进入 Step 3 回退，不启动机器人。

- [ ] **Step 2: 双重验证全局命令和 package.json**

Run:

```powershell
$versionOutput = & 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
$commandExit = $LASTEXITCODE
$package = Get-Content -LiteralPath 'C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\package.json' -Raw -Encoding utf8 | ConvertFrom-Json
Write-Output $versionOutput
Write-Output "PACKAGE_VERSION=$($package.version)"
if ($commandExit -ne 0 -or $versionOutput -ne 'codex-cli 0.144.6' -or $package.version -ne '0.144.6') { exit 45 }
Write-Output 'PASS_GLOBAL_UPGRADE'
```

Expected: 命令与 package.json 都是 0.144.6，并输出 `PASS_GLOBAL_UPGRADE`。退出码 45 立即进入 Step 3。

- [ ] **Step 3: 仅在升级或验证失败时回退 0.144.2**

Run only after exit code 44 or 45:

```powershell
$npmCache = 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\npm-cache'
& 'C:\Program Files\nodejs\npm.cmd' install --global --cache $npmCache --no-audit --no-fund '@openai/codex@0.144.2'
if ($LASTEXITCODE -ne 0) { throw "rollback install failed with exit code $LASTEXITCODE" }
$versionOutput = & 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
$package = Get-Content -LiteralPath 'C:\Users\64183\AppData\Roaming\npm\node_modules\@openai\codex\package.json' -Raw -Encoding utf8 | ConvertFrom-Json
if ($versionOutput -ne 'codex-cli 0.144.2' -or $package.version -ne '0.144.2') { throw 'rollback verification failed' }
Write-Output 'PASS_GLOBAL_ROLLBACK'
```

Expected: 输出 `PASS_GLOBAL_ROLLBACK`；之后执行 Task 5 恢复机器人并报告升级失败。

### Task 5: 按原 Bridge 映射精确重启三个机器人

**Files:**
- Execute unchanged: two existing Bridge entry files.
- Append normally: each profile's existing `logs\bridge-*.jsonl`.
- Do not execute the unified launcher because it also contains out-of-scope `codex` profile.

**Interfaces:**
- Consumes: 已验证的全局 0.144.6，或隔离／升级失败后仍可用的 0.144.2。
- Produces: 三个指定 profile 各有一个新的 Bridge PID，且 Bridge 路径未变化。

- [ ] **Step 1: 仅启动三个指定 profile，并保持各自控制台可见**

Run with permission to open three visible console windows:

```powershell
$env:LARK_CHANNEL_HOME = 'C:\Users\64183\.lark-channel'
$node = 'C:\Program Files\nodejs\node.exe'
$targets = @(
  [pscustomobject]@{
    Profile='codex-guide-test'
    Bridge='E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js'
    WorkingDirectory='E:\Codex Chat\lark-channel-bridge-guide'
  },
  [pscustomobject]@{
    Profile='ecommerce-video'
    Bridge='C:\Users\64183\AppData\Roaming\npm\node_modules\lark-channel-bridge\bin\lark-channel-bridge.mjs'
    WorkingDirectory='E:\Codex Chat\电商产品视频生成工作流'
  },
  [pscustomobject]@{
    Profile='uav-llm-sim-guide'
    Bridge='E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js'
    WorkingDirectory='C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真'
  }
)
foreach ($target in $targets) {
  $argumentLine = '"' + $target.Bridge + '" run --profile "' + $target.Profile + '"'
  Start-Process -FilePath $node -ArgumentList $argumentLine -WorkingDirectory $target.WorkingDirectory -WindowStyle Normal
}
Start-Sleep -Seconds 6
```

Expected: 只打开三个目标 Bridge 控制台；不启动 `codex` profile，不改变任何启动器文件。

- [ ] **Step 2: 核验 profile 状态和完整命令行映射**

Run with elevated process read permission:

```powershell
$env:LARK_CHANNEL_HOME = 'C:\Users\64183\.lark-channel'
& 'C:\Program Files\nodejs\node.exe' 'E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js' profile list
$targets = @(
  [pscustomobject]@{ Profile='codex-guide-test'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' },
  [pscustomobject]@{ Profile='ecommerce-video'; BridgeHint='AppData\Roaming\npm\node_modules\lark-channel-bridge\bin\lark-channel-bridge.mjs' },
  [pscustomobject]@{ Profile='uav-llm-sim-guide'; BridgeHint='lark-channel-bridge-guide\source\package\dist\cli.js' }
)
$nodeProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' -and $_.CommandLine })
$matches = foreach ($target in $targets) {
  $profilePattern = '--profile\s+"?' + [regex]::Escape($target.Profile) + '"?'
  $items = @($nodeProcesses | Where-Object {
    $_.CommandLine -match $profilePattern -and $_.CommandLine.Replace('/','\') -like ('*' + $target.BridgeHint + '*')
  })
  if ($items.Count -ne 1) { throw "restart validation failed for $($target.Profile): found $($items.Count)" }
  [pscustomobject]@{ Profile=$target.Profile; ProcessId=$items[0].ProcessId; CommandLine=$items[0].CommandLine }
}
$matches | Format-List
& 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
```

Expected: 三个 profile 均显示新 PID，完整命令行保持原 Bridge 映射；版本为成功分支的 0.144.6，或失败恢复分支的 0.144.2。

- [ ] **Step 3: 如果 0.144.6 下任一 Bridge 无法保持运行，执行恢复分支**

Action: 重新使用 Task 2 的精确匹配逻辑停止已启动的目标进程；执行 Task 4 Step 3 回退 0.144.2；再执行 Task 5 Step 1 和 Step 2 一次。若回退后仍无法启动，停止并报告，不切换 Bridge、不修改 profile。

Expected: 最终至少恢复到三个目标 profile 在 0.144.2 下的原运行状态；不得为了启动成功改用其他 Bridge。

### Task 6: 真实飞书消息验收、失败回退和临时目录清理

**Files:**
- Read only: `C:\Users\64183\.lark-channel\profiles\uav-llm-sim-guide\logs\bridge-*.jsonl`
- Delete only after verified success or completed rollback: `C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真\output\codex-model-cache-error-fix-staging\`

**Interfaces:**
- Consumes: 已运行的无人机机器人和用户发送的一条真实飞书消息。
- Produces: 同一 traceId 的 `run/completed`、`card/final terminal=done`，且该次运行没有目标字段错误；失败则恢复 0.144.2。

- [ ] **Step 1: 请用户发送固定测试消息**

Action: 暂停，请用户在无人机机器人中发送：`请回复：机器人状态正常。` 用户确认收到回复后再继续。

- [ ] **Step 2: 以最新完成任务的 traceId 检查这次真实消息**

Run:

```powershell
$logDir = 'C:\Users\64183\.lark-channel\profiles\uav-llm-sim-guide\logs'
$logs = Get-ChildItem -LiteralPath $logDir -File -Filter 'bridge-*.jsonl' | Sort-Object Name
$events = foreach ($log in $logs) {
  Get-Content -LiteralPath $log.FullName -Encoding utf8 | ForEach-Object {
    try {
      $_ | ConvertFrom-Json
    } catch {}
  }
}
$started = @($events | Where-Object { $_.phase -eq 'run' -and $_.event -eq 'started' }) | Select-Object -Last 1
if (-not $started) { throw 'no run/started event found for the user test' }
$completed = @($events | Where-Object {
  $_.phase -eq 'run' -and $_.event -eq 'completed' -and $_.result -eq 'normal' -and $_.traceId -eq $started.traceId
}) | Select-Object -Last 1
if (-not $completed) { throw 'latest user test did not reach run/completed result=normal' }
$done = @($events | Where-Object {
  $_.phase -eq 'card' -and $_.event -eq 'final' -and $_.terminal -eq 'done' -and $_.traceId -eq $completed.traceId
}) | Select-Object -Last 1
if (-not $done) { throw 'no matching card/final terminal=done event' }
$fieldErrors = @($events | Where-Object {
  $_.traceId -eq $completed.traceId -and [string]$_.line -match 'supports_reasoning_summaries'
})
if ($fieldErrors.Count -ne 0) { $fieldErrors | ConvertTo-Json -Depth 6; throw 'target cache error still present in the user test run' }
[pscustomobject]@{
  TraceId = $started.traceId
  RunStarted = $started.ts
  RunCompleted = $completed.ts
  CardFinalDone = $done.ts
  SupportsReasoningSummariesErrors = $fieldErrors.Count
} | Format-List
```

Expected: 用户刚发送的最新任务在同一 traceId 下同时具有成功的 `run/completed` 和 `card/final terminal=done`，错误数为 0；同时向用户报告该 traceId 和完成时间，便于用户核对确为刚才的消息。

- [ ] **Step 3: 真实消息失败时回退**

Action: 如果用户没有正常回复、缺少完成事件、卡片不是 `terminal=done`，或出现新的目标字段错误，则保存工具输出；重新执行 Task 2 精确停止三个目标进程，执行 Task 4 Step 3 回退 0.144.2，再执行 Task 5 恢复三个机器人。完成恢复后报告失败证据，不继续尝试 alpha、缓存手改、缓存删除或 Bridge 修改。

Expected: 失败不会扩大修复范围，三个机器人恢复在 0.144.2 下运行。

- [ ] **Step 4: 成功或完成回退后，安全清理本次 staging 目录**

Run:

```powershell
$workspaceRoot = (Resolve-Path 'C:\Users\64183\.codex\worktrees\7abe\无人机集群与LLM仿真').Path
$stageRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot 'output\codex-model-cache-error-fix-staging'))
if (-not $stageRoot.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
  throw "refusing cleanup outside workspace: $stageRoot"
}
if (Test-Path -LiteralPath $stageRoot) {
  Remove-Item -LiteralPath $stageRoot -Recurse -Force
}
if (Test-Path -LiteralPath $stageRoot) { throw 'staging cleanup failed' }
Write-Output 'PASS_STAGING_CLEANUP'
```

Expected: 只删除本次在工作区创建的唯一 staging 目录，输出 `PASS_STAGING_CLEANUP`；不删除 `models_cache.json` 或任何 profile 数据。

- [ ] **Step 5: 最终核验并交付**

Run:

```powershell
& 'C:\Users\64183\AppData\Roaming\npm\codex.cmd' --version
$cachePath = 'C:\Users\64183\.codex\models_cache.json'
$cacheFile = Get-Item -LiteralPath $cachePath
$cacheHash = Get-FileHash -LiteralPath $cachePath -Algorithm SHA256
[pscustomobject]@{
  CachePath = $cacheFile.FullName
  CacheLength = $cacheFile.Length
  CacheLastWriteTime = $cacheFile.LastWriteTime
  CacheSha256 = $cacheHash.Hash
} | Format-List
$env:LARK_CHANNEL_HOME = 'C:\Users\64183\.lark-channel'
& 'C:\Program Files\nodejs\node.exe' 'E:\Codex Chat\lark-channel-bridge-guide\source\package\dist\cli.js' profile list
```

Expected success branch: `codex-cli 0.144.6`，三个指定 profile 均有 PID，真实消息日志验收通过。Expected recovery branch: `codex-cli 0.144.2`，三个指定 profile 均有 PID，并明确报告候选测试、升级或真实消息在哪一步失败。
