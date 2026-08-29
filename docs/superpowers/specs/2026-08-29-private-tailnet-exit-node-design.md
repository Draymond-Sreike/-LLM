# 私有 Tailnet 出口节点与电脑机场代理试验设计

> 状态：用户已确认设计方向；尚未获准实施具体网络设置。
>
> 目标：让 iPhone/iPad 只启用 Tailscale，仍保持私有 HTML 预览只限 Tailnet 设备访问；在启用出口节点期间，手机的外网流量由电脑现有的机场代理提供，以便 Codex 可用。

## 1. 已确认需求与边界

- iPhone/iPad 不再同时运行 Shadowrocket 与 Tailscale；Tailscale 是移动端唯一的系统 VPN。
- 用户只明确要求 Codex 在 Tailscale 期间具备机场网络能力；为降低首版复杂度，用户接受出口节点期间全部非 Tailnet 外网流量都暂时经电脑转发。
- `chapter4_simulation` 预览继续使用现有私有 Tailscale Serve；不得启用 Funnel、路由器端口映射、`0.0.0.0` 监听或任何公网预览链接。
- 不读取、打印、上传或改写机场订阅、节点地址、密码、Cookie、账户信息或 API 密钥。
- 不创建开机自启、计划任务、Windows 服务或注册表常驻项。电脑关闭、休眠或未启动预览时，相关能力自然不可用。
- 此次仅做可撤销的试验；不把“iPhone 全流量出口”承诺为长期默认行为。

## 2. 现状证据

- 电脑已登录同一 Tailnet；现有私有预览入口仅由 Tailscale Serve 提供，且此前核验过没有 Funnel。
- 本机 Tailscale CLI 提供 `--advertise-exit-node`，与官方出口节点能力一致。
- 当前电脑的 Tailscale 网卡未开启 IP 转发，符合尚未作为出口节点的预期。
- 当前机场代理由本机 `verge-mihomo` 提供，系统代理指向回环地址；该代理对未登录的 OpenAI 公开端点可建立 HTTPS 连接。
- 当前未发现 Clash/Mihomo 的 TUN 虚拟网卡。因此现有“系统代理”只能服务遵守系统代理设置的电脑程序，不能直接承接经 Tailscale 转发而来的手机流量。
- Tailscale 官方将 Windows 出口节点标为仍在优化的用户态实现；它需要电脑保持唤醒，并为出口节点后的设备提供 DNS。首版仅供这一台电脑与用户自己的移动设备试用，不承担高并发或常驻网关职责。

以上检查不包含机场账号、订阅或节点内容。

## 3. 采用架构

```text
iPhone / iPad
  └─ 仅开启 Tailscale，并手动选择电脑为出口节点
       ├─ 私有网页：仍走 Tailnet → 电脑的 Tailscale Serve → 127.0.0.1 预览服务
       └─ 非 Tailnet 外网流量：走 Tailnet → 电脑
                                        └─ Mihomo/Clash TUN → 用户既有机场 → Codex / Internet
```

移动端不再需要 Shadowrocket。出口节点并不使预览网页公开：预览请求仍需要移动端先加入同一 Tailnet，且现有 Serve 路由保持私有。

## 4. 必要配置与安全护栏

### 4.1 电脑代理层

先以当前 Clash Verge Rev/Mihomo 的官方 TUN 模式承接系统级流量；不得试图从本地配置文件中提取或复制机场订阅。

配置时必须保留以下绕过规则，避免将 Tailnet 自己的链路再次送入机场代理造成循环：

- Tailscale 虚拟网段及本地 Tailnet 名称解析；
- 电脑本机回环服务；
- Tailscale 控制与中继所需连接。

TUN 切换是本设计风险最高的步骤：它可能影响电脑现有网络。因此实施前必须记录当前“系统代理已启用、TUN 未启用”的基线；若连通性验证失败，立即恢复此基线。

在广告出口节点前，实施必须先验证 Mihomo 的 TUN 路由确实能够代理一个由本机进程发出的、非 Tailnet 的 HTTPS 请求，同时不截获 Tailnet、回环、Tailscale 控制与中继连接。仅看到 TUN 虚拟网卡出现不足以证明出口流量会正确经过机场。

### 4.2 Tailscale 层

仅在代理层完成本机验证后，才在电脑上广告出口节点；不得广告子网路由、不得启用 Funnel，也不得改动已有 443/8443 私有预览 Serve 路由。

出口节点被广告后，还需由同一 Tailnet 的管理员在官方管理界面批准（若管理界面要求）。iPhone/iPad 是否使用出口节点由用户在 Tailscale App 中显式选择；助手不得代替用户在移动设备上切换 VPN 或登录账户。

### 4.3 失效行为

- 机场代理或 TUN 层不可用：不广告出口节点；保留当前私有预览，不把流量改走公开网络。
- Tailscale 出口设置被拒绝或 Tailnet 管理页未批准：停止在该点，报告状态，不尝试绕过。
- 出口节点启用后 Codex 不可访问、预览异常或电脑网络受影响：按第 6 节立即回滚。

## 5. 验收标准

在用户手动选择该出口节点后，必须同时满足：

1. iPhone/iPad 仅开启 Tailscale 时，能够正常访问私有预览首页和一个具体 HTML 页面。
2. iPhone/iPad 的 Codex 能正常联网；该项由用户在已登录的移动端实际确认，助手不读取用户会话或账户内容。
3. 电脑本机仍可通过既有机场代理访问 OpenAI 的公开 HTTPS 端点。
4. `tailscale serve status --json` 仍只包含预览的 443 → `127.0.0.1:18766` 与 8443 → `127.0.0.1:3000` 私有路由，且 Funnel 为空。
5. 不出现面向公网的监听、路由器端口映射或泄露机场配置的日志、文件或聊天输出。

延迟不是本试验的无条件验收项：出口节点解决的是 iOS 双 VPN 冲突；若蜂窝网络到电脑的 Tailnet 链路本身不稳定，仍需单独诊断。

Windows 出口节点在电脑睡眠后不可用。本设计不修改电源策略；用户需要使用时自行保持电脑唤醒。

## 6. 回滚

以下操作按“先移动端、后电脑端”的顺序进行，且只作用于本次试验创建的状态：

1. 用户在 iPhone/iPad 的 Tailscale App 取消选择电脑出口节点。
2. 电脑停止广告出口节点；不触碰已有 Serve 路由。
3. 若本次试验启用了 Clash/Mihomo TUN，则关闭它，恢复试验前的“系统代理已启用、TUN 未启用”状态。
4. 重新检查电脑网络、私有预览首页和 Serve/Funnel 状态。

回滚不删除任何 Tailscale 登录、机场订阅、HTML 页面、项目文件或其他既有网络配置。

## 7. 未采用方案

- **两款 iOS VPN 同时运行：** 不采用。Tailscale 与 Shadowrocket 都占用 iOS 系统 VPN 通道，不能作为稳定方案。
- **公网 HTTPS + 密码：** 不采用。虽然可避免 VPN 冲突，但会改变“仅私有 Tailnet 可访问”的安全边界。
- **新购 VPS/云出口：** 不采用首版。会增加账户、费用、维护和新的公网信任边界；当前电脑已有可验证的代理基础。
- **仅路由 Codex 域名：** 暂不采用。需要额外的按域名路由网关和域名维护，复杂度高于用户已接受的全流量出口试验。

## 8. 依据

- Tailscale 官方“Exit nodes (route all traffic)”文档：出口节点需设备广告、Tailnet 管理员允许、客户端显式选择；出口期间使用默认路由承接非 Tailnet 外网流量。
  <https://tailscale.com/kb/1103/exit-nodes>
- Clash Verge Rev 开源项目说明：Windows 版区分系统代理与 TUN（虚拟网卡）模式。
  <https://github.com/clash-verge-rev/clash-verge-rev>

社区资料检索中，GitHub 搜索被限流、知乎搜索被站点拒绝；本设计不依赖这些未经核验的内容，而以官方 Tailscale 文档、Clash Verge Rev 公开说明和本机只读状态为依据。
