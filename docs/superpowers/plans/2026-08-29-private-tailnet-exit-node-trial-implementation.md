# 私有 Tailnet 出口节点试验实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不公开 HTML 预览、不让 iPhone/iPad 同时运行 Shadowrocket 的前提下，验证电脑能否作为同一 Tailnet 的私有出口节点，让移动端使用电脑现有机场代理访问 Codex。

**Architecture:** 移动端只连接 Tailscale，并临时选择电脑作为出口节点；电脑上的 Mihomo/Clash TUN 负责将非 Tailnet 外网流量交给既有机场代理。现有 `tailscale serve` 私有预览保持原样，所有改动均有明确的反向操作。

**Tech Stack:** Windows 11、Tailscale 1.102.3、Tailscale Windows 用户态出口节点、Clash Verge Rev/Mihomo、PowerShell、iOS/iPadOS Tailscale App。

**Spec:** `docs/superpowers/specs/2026-08-29-private-tailnet-exit-node-design.md`

## Global Constraints

- 只处理当前电脑、当前同一 Tailnet 和用户自己的 iPhone/iPad；不得新增设备、子网路由、出口节点集群、VPS 或公网服务。
- 预览继续仅由现有 Serve 私有路由提供：443 → `127.0.0.1:18766`、8443 → `127.0.0.1:3000`；Funnel 必须为空。
- 禁止使用 `tailscale up`、`tailscale serve reset`、Funnel、路由器端口映射、`0.0.0.0` 监听、注册表手改、Windows 电源策略修改或开机自启。
- 只使用 `tailscale set --advertise-exit-node=true|false` 管理本次出口广告；绝不修改现有 Serve 路由。
- 不打开、不复制、不输出机场订阅、节点地址、账号、Cookie、密码或 API 密钥。测试只访问公开且未登录的 OpenAI HTTPS 端点。
- Windows 出口节点是用户态能力；电脑休眠即不可用。本试验不改变电脑休眠策略。
- 任一网络验证失败时，立即执行 Task 5 回滚，不尝试第二套路由、端口转发或公网替代方案。
- TUN/Service Mode 的系统级切换、Tailscale 管理台批准和移动端出口节点选择均需在动作发生前得到用户本人确认；助手不得替用户登录、输入密码或处理验证码。

---

## File Structure

- `docs/superpowers/specs/2026-08-29-private-tailnet-exit-node-design.md`：已确认的安全边界、架构和回滚契约；实施前后只读引用，不写入运行数据。
- `docs/superpowers/plans/2026-08-29-private-tailnet-exit-node-trial-implementation.md`：本实施步骤；不创建脚本、配置文件或包含敏感信息的日志。
- Windows/Tailscale/Clash 运行状态：仅通过命令和 UI 临时检查，不写入仓库。

## Trial State Model

| State | Tailscale exit advertisement | Clash TUN | Mobile exit selection | Expected behavior |
|---|---:|---:|---:|---|
| Baseline | off | off | none | 当前私有预览可用；电脑自身使用系统代理 |
| Proxy-ready | off | on | none | 电脑通过 TUN 正常上网，Tailnet 和私有预览保持可用 |
| Advertised | on and admin-approved | on | none | 移动端可看见电脑，但尚未将流量交给它 |
| Trial active | on and admin-approved | on | computer selected | 移动端只开 Tailscale；私有预览和 Codex 均待验收 |
| Rolled back | off | off | none | 恢复 Baseline，不影响现有 Serve 预览 |

### Task 1: Record a non-secret baseline and enforce preconditions

**Files:**
- Read: `docs/superpowers/specs/2026-08-29-private-tailnet-exit-node-design.md`
- No project files are created or changed.

**Interfaces:**
- Consumes: existing Tailscale service, private preview service, existing Mihomo system proxy.
- Produces: an in-memory `baseline` object with booleans only; no IP address, proxy URL, subscription, credential or raw configuration is persisted.

- [ ] **Step 1: Read and restate the stop conditions to the user before changing anything**

State that the trial stops and rolls back if: the private preview fails, Funnel is non-empty, Clash TUN breaks desktop networking, the exit node cannot be approved, or the mobile test fails. State that no public route and no router change are in scope.

- [ ] **Step 2: Run the baseline health check with administrator permission**

Run from the project worktree:

```powershell
$ErrorActionPreference = 'Stop'
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
$previewResponse = Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 -Uri 'http://127.0.0.1:18766/'
$proxy = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
$tun = @(Get-NetAdapter -ErrorAction SilentlyContinue |
  Where-Object {
    $looksLikeTun = $_.Name -match '(?i)clash|mihomo|wintun|tun' -or $_.InterfaceDescription -match '(?i)clash|mihomo|wintun|tun'
    $isTailscaleTunnel = $_.Name -eq 'Tailscale' -and $_.InterfaceDescription -eq 'Tailscale Tunnel'
    $looksLikeTun -and -not $isTailscaleTunnel
  })
if ($previewResponse.StatusCode -ne 200) { throw '私有预览首页未返回 HTTP 200。' }
if ($null -ne $serve.Funnel) { throw '发现 Funnel；本试验不得继续。' }
if ([int]$proxy.ProxyEnable -ne 1) { throw '电脑原有系统代理未启用；停止以避免改变用户日常网络。' }
if ($tun.Count -ne 0) { throw '发现既有 TUN 虚拟网卡；停止并人工确认现状，不能覆盖。' }
[pscustomobject]@{
  PreviewHttp200 = $true
  FunnelEmpty = $true
  SystemProxyEnabled = $true
  ClashTunInitiallyOff = $true
  PreviewServe443 = ($null -ne $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:443')
  DevelopmentServe8443 = ($null -ne $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:8443')
} | ConvertTo-Json -Compress
```

Expected: all six booleans are `true`. `ClashTunInitiallyOff` excludes Tailscale's own `Tailscale Tunnel` adapter. The command must not print the system proxy value itself.

- [ ] **Step 3: Verify the existing local proxy can reach an unauthenticated OpenAI endpoint**

```powershell
$response = & curl.exe --proxy 'http://127.0.0.1:7897' --connect-timeout 15 --max-time 25 -sS -o NUL -w '%{http_code}' 'https://api.openai.com/v1/models'
if ($LASTEXITCODE -ne 0 -or $response -notin @('401','403')) {
  throw "既有代理无法得到预期的未认证响应：$response"
}
Write-Output ('PROXY_OPENAI_STATUS=' + $response)
```

Expected: `401` or `403`; either demonstrates HTTPS arrived at OpenAI without using credentials. Any other result ends the trial before TUN is enabled.

- [ ] **Step 4: Do not commit**

This task creates no repository artifact. Do not store runtime output, IP values, proxy configuration, airport data or mobile device details in Git.

### Task 2: Enable and validate the existing Mihomo TUN layer, with an immediate rollback gate

**Files:**
- No project files are changed.
- Do not export or edit the active Clash subscription/profile.

**Interfaces:**
- Consumes: the healthy Task 1 baseline and the already running Clash Verge Rev installation.
- Produces: either the `Proxy-ready` state or a completed rollback to `Baseline`.

- [ ] **Step 1: Obtain action-time consent immediately before enabling TUN/Service Mode**

Explain that TUN changes Windows routing and may temporarily interrupt desktop networking. If the application asks to install or elevate its existing Service Mode component, stop at that dialog and ask the user to confirm the specific prompt. Do not download any software, import a new profile, or reveal a subscription.

- [ ] **Step 2: Enable only the installed Clash Verge Rev TUN control**

In the already installed Clash Verge Rev UI, open the main settings or tray panel, locate its `TUN Mode`/`TUN` switch, and turn it on. If the UI exposes a separate `Service Mode` requirement, use only its built-in enable path after the consent from Step 1. Do not change proxy groups, rules, subscriptions, port numbers, DNS providers, global mode, startup settings, or profiles.

- [ ] **Step 3: Re-observe the computer state immediately after the UI change**

```powershell
$ErrorActionPreference = 'Stop'
$tun = @(Get-NetAdapter -ErrorAction SilentlyContinue |
  Where-Object {
    $looksLikeTun = $_.Name -match '(?i)clash|mihomo|wintun|tun' -or $_.InterfaceDescription -match '(?i)clash|mihomo|wintun|tun'
    $isTailscaleTunnel = $_.Name -eq 'Tailscale' -and $_.InterfaceDescription -eq 'Tailscale Tunnel'
    $looksLikeTun -and -not $isTailscaleTunnel
  })
if ($tun.Count -eq 0) { throw 'TUN 开关已操作但未发现虚拟网卡。' }
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
$previewResponse = Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 -Uri 'http://127.0.0.1:18766/'
if ($previewResponse.StatusCode -ne 200) { throw '启用 TUN 后私有预览首页不可用。' }
if ($null -ne $serve.Funnel) { throw '启用 TUN 后发现 Funnel。' }
[pscustomobject]@{ ClashTunPresent=$true; PreviewHttp200=$true; FunnelEmpty=$true } | ConvertTo-Json -Compress
```

Expected: `ClashTunPresent`、`PreviewHttp200`、`FunnelEmpty` are all `true`. Any failure skips directly to Task 5.

- [ ] **Step 4: Verify that a no-proxy local process can reach the public OpenAI endpoint while TUN is active**

```powershell
$openAiStatus = & curl.exe --noproxy '*' --connect-timeout 15 --max-time 25 -sS -o NUL -w '%{http_code}' 'https://api.openai.com/v1/models'
if ($LASTEXITCODE -ne 0 -or $openAiStatus -notin @('401','403')) {
  throw "TUN 活跃时公开 OpenAI 测试未得到预期响应：$openAiStatus"
}
Write-Output ('TUN_OPENAI_STATUS=' + $openAiStatus)
```

Expected: the endpoint returns `401` or `403`. This is a non-secret connectivity check, not an IP or egress comparison. Continue only if the private preview, Tailscale status and OpenAI response all remain healthy.

- [ ] **Step 5: Verify that Tailscale itself remains connected without proxy-loop symptoms**

```powershell
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$status = & $ts status --json | ConvertFrom-Json
if ($status.BackendState -ne 'Running' -or -not $status.Self.Online) {
  throw '启用 TUN 后 Tailscale 未保持 Running/Online。'
}
Write-Output ('TAILSCALE_BACKEND=' + $status.BackendState)
Write-Output ('TAILSCALE_SELF_ONLINE=' + $status.Self.Online)
```

Expected: `Running` and `True`. A timeout, repeated reconnect, unavailable private preview, or any proxy-loop symptom triggers Task 5 rather than manual rule editing.

- [ ] **Step 6: Do not commit**

The TUN state is an external, reversible system setting. Do not write its runtime values or any proxy data into the repository.

### Task 3: Advertise the computer as a private exit node and obtain Tailnet approval

**Files:**
- No project files are changed.

**Interfaces:**
- Consumes: healthy `Proxy-ready` state from Task 2.
- Produces: `Advertised` state only after the Tailnet administrator authorizes it.

- [ ] **Step 1: Re-check that no public service configuration is present**

```powershell
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
if ($null -ne $serve.Funnel) { throw 'Funnel 非空，禁止广告出口节点。' }
if ($null -eq $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:443') { throw '预览 443 私有路由缺失。' }
if ($null -eq $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:8443') { throw '开发网页 8443 私有路由缺失。' }
Write-Output 'SERVE_PRIVATE_PRECONDITION=OK'
```

Expected: `SERVE_PRIVATE_PRECONDITION=OK`.

- [ ] **Step 2: Obtain action-time consent immediately before advertising the exit node**

State the exact persistent effect: this advertises the current computer as an available private Tailnet exit node; it does not publish any webpage or change existing Serve routes. Explain that the next command has a paired rollback command.

- [ ] **Step 3: Advertise the exit node with the narrow Tailscale preference command**

```powershell
& 'C:\Apps\Tailscale\tailscale.exe' set --advertise-exit-node=true
if ($LASTEXITCODE -ne 0) { throw 'Tailscale 未能广告出口节点。' }
Write-Output 'EXIT_NODE_ADVERTISEMENT_REQUESTED=true'
```

Expected: exit code `0`. Do not use `tailscale up`, `tailscale serve`, `tailscale funnel`, `--advertise-routes`, or any DNS/hostname setting in this task.

- [ ] **Step 4: Hand off Tailnet-administration approval to the user**

Ask the user to open `https://login.tailscale.com/admin/machines`, locate this computer, open **Edit route settings**, and enable **Use as exit node**. Do not log in, click account approval, enter a password, solve a CAPTCHA, or accept an unexpected account-security prompt for the user.

Expected: the computer becomes selectable as an exit node on the user's iPhone/iPad. If the route cannot be approved, run Task 5.

- [ ] **Step 5: Confirm private preview routes are unchanged after advertisement**

```powershell
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
$previewResponse = Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 -Uri 'http://127.0.0.1:18766/'
if ($previewResponse.StatusCode -ne 200 -or $null -ne $serve.Funnel) {
  throw '出口广告后预览或私有边界发生异常。'
}
Write-Output 'POST_ADVERTISEMENT_PRIVATE_PREVIEW=OK'
```

Expected: `POST_ADVERTISEMENT_PRIVATE_PREVIEW=OK`.

- [ ] **Step 6: Do not commit**

Advertising a node is live Tailnet state, not a repository change. Keep any command output ephemeral and free of identifiers beyond the user-visible device name.

### Task 4: User-controlled iPhone/iPad activation and end-to-end acceptance

**Files:**
- No project files are changed.

**Interfaces:**
- Consumes: Tailnet-approved `Advertised` state.
- Produces: either user-confirmed `Trial active` behavior or a rollback trigger.

- [ ] **Step 1: Hand off the mobile exit-node selection to the user**

On each mobile device the user wants to test: open the Tailscale app, open **Exit Node**, select this computer, and leave **Allow LAN access** off for the first trial. Confirm the selected exit node is visibly active. Do not enable Shadowrocket at the same time.

- [ ] **Step 2: Verify the private preview remains private and usable**

The user opens:

```text
https://liangsir-legion.tailc9e7f7.ts.net/
```

Then opens one concrete `chapter4_simulation` HTML card. Expected: both pages load with Tailscale as the only mobile VPN; no password, public address, Funnel or router configuration is involved.

- [ ] **Step 3: Verify Codex without inspecting user data**

The user opens their already signed-in Codex/ChatGPT mobile experience and performs one ordinary read-only interaction, such as opening its home screen or sending a short non-sensitive test message. Expected: the service is reachable. The assistant must not access the user's account, conversation contents, Cookie, OTP, password or chat history.

- [ ] **Step 4: Re-run desktop private-boundary checks**

```powershell
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
$local = Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 -Uri 'http://127.0.0.1:18766/'
if ($local.StatusCode -ne 200) { throw '本地预览异常。' }
if ($null -ne $serve.Funnel) { throw '验收时发现 Funnel。' }
if ($null -eq $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:443') { throw '验收时 443 私有预览路由缺失。' }
if ($null -eq $serve.Web.'liangsir-legion.tailc9e7f7.ts.net:8443') { throw '验收时 8443 私有开发路由缺失。' }
Write-Output 'PRIVATE_BOUNDARY_ACCEPTANCE=OK'
```

Expected: `PRIVATE_BOUNDARY_ACCEPTANCE=OK`.

- [ ] **Step 5: Ask the user whether to keep the active trial or revert immediately**

If the user reports both private preview and Codex work, ask whether they want the temporary configuration to stay active while the computer remains awake. Do not make it a boot-time default. If the user reports any failure or prefers not to keep it, perform Task 5.

- [ ] **Step 6: Do not commit**

End-to-end acceptance uses the user's mobile device and live network state. Do not commit user results, device identifiers, network measurements or account-related data.

### Task 5: Roll back to the exact pre-trial networking model

**Files:**
- No project files are changed.

**Interfaces:**
- Consumes: any state from Tasks 1–4.
- Produces: restored `Baseline` state with the TUN switch off; a dormant virtual adapter may remain installed.

- [ ] **Step 1: Have the user remove the mobile exit-node selection first**

The user opens Tailscale on the iPhone/iPad, goes to **Exit Node**, selects **None**, and confirms the exit node indicator is no longer active. This prevents the device from depending on a computer that is about to stop advertising the route.

- [ ] **Step 2: Withdraw only the exit-node advertisement**

```powershell
& 'C:\Apps\Tailscale\tailscale.exe' set --advertise-exit-node=false
if ($LASTEXITCODE -ne 0) { throw '无法撤销出口节点广告；停止并向用户报告。' }
Write-Output 'EXIT_NODE_ADVERTISEMENT_REQUESTED=false'
```

Expected: exit code `0`. Do not use `tailscale serve reset`, do not change Serve routes, and do not log out of Tailscale.

- [ ] **Step 3: Obtain action-time consent before turning off TUN/Service Mode**

Explain that the final system-level change returns the already installed Clash Verge Rev to its original non-TUN state. If it shows a confirmation dialog, user confirms it; do not uninstall the program or remove its service/profile.

- [ ] **Step 4: Turn off only the TUN switch that this trial turned on**

In Clash Verge Rev, turn off `TUN Mode`. If its built-in Service Mode must remain installed for the app, leave it installed; the required restored state is TUN off and the original system proxy behavior preserved. Do not alter rules, proxy groups, subscriptions, DNS, ports or startup settings.

- [ ] **Step 5: Verify restored baseline and the private preview boundary**

```powershell
$ErrorActionPreference = 'Stop'
$ts = 'C:\Apps\Tailscale\tailscale.exe'
$serve = & $ts serve status --json | ConvertFrom-Json
$previewResponse = Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 -Uri 'http://127.0.0.1:18766/'
$proxy = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
$tun = @(Get-NetAdapter -ErrorAction SilentlyContinue |
  Where-Object {
    $looksLikeTun = $_.Name -match '(?i)clash|mihomo|wintun|tun' -or $_.InterfaceDescription -match '(?i)clash|mihomo|wintun|tun'
    $isTailscaleTunnel = $_.Name -eq 'Tailscale' -and $_.InterfaceDescription -eq 'Tailscale Tunnel'
    $looksLikeTun -and -not $isTailscaleTunnel
  })
if ($previewResponse.StatusCode -ne 200) { throw '回滚后私有预览未恢复。' }
if ($null -ne $serve.Funnel) { throw '回滚后发现 Funnel。' }
if ([int]$proxy.ProxyEnable -ne 1) { throw '回滚后原有系统代理未恢复。' }
[pscustomobject]@{
  PreviewHttp200 = $true
  FunnelEmpty = $true
  SystemProxyEnabled = $true
  ClashTunDisableRequested = $true
  NonTailscaleTunAdapterPresentAfterDisable = ($tun.Count -ne 0)
} | ConvertTo-Json -Compress
```

Expected: `PreviewHttp200`、`FunnelEmpty`、`SystemProxyEnabled` and `ClashTunDisableRequested` are `true`. `NonTailscaleTunAdapterPresentAfterDisable` is informational only: the installed Service Mode can retain a dormant virtual adapter after TUN is switched off. If it is `true`, report the state; do not delete adapters or edit the registry.

- [ ] **Step 6: Do not commit**

The rollback deliberately leaves no repository changes. Report only the restored high-level state; never print sensitive egress identifiers or airport settings.

## Plan Self-Review

- Spec coverage: Task 1 protects the current private Serve boundary; Task 2 validates the only missing local proxy capability; Task 3 performs the narrow exit advertisement and user-only administrative approval; Task 4 supplies device-level acceptance; Task 5 restores the baseline.
- Safety coverage: every external setting has a paired rollback step; no task exposes credentials, enables Funnel, touches router settings, creates an autostart item, or edits the existing preview code. Tailscale's own `Tailscale Tunnel` adapter is explicitly excluded from Clash/Mihomo TUN detection.
- Interface consistency: Task 2 consumes the healthy Task 1 baseline and the installed Mihomo client; Task 3 only begins from a verified `Proxy-ready` state; Task 4 only begins after tailnet approval; Task 5 applies from every earlier state without relying on virtual-adapter removal.
- Placeholder scan: no `TODO`, `TBD`, “implement later”, or unspecified routing action remains.
