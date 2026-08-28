# Private Remote HTML Preview Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a private, on-demand Tailscale preview home page that lets the user's iPhone, iPad, and computer independently open the approved Chapter 4 HTML previews and a separately proxied local port-3000 service.

**Architecture:** A Python-standard-library HTTP server binds only to `127.0.0.1:8766`, exposes a narrow read-only view of `chapter4_simulation`, and renders a self-refreshing home page. A separate controller starts/stops that local process and configures only two inspected Tailscale Serve HTTPS listeners: `443 → 127.0.0.1:8766` and `8443 → 127.0.0.1:3000`; it refuses any existing or externally changed listener instead of replacing it.

**Tech Stack:** Python 3.10+ standard library (`http.server`, `http.client`, `subprocess`, `json`, `pathlib`, `secrets`, `unittest`), installed Tailscale CLI 1.102.3, Tailscale Serve (never Funnel).

**Spec:** `docs/superpowers/specs/2026-08-28-private-remote-html-preview-design.md`

## Global Constraints

- Serve only direct-child `chapter4_simulation/*.html` entries in the home-page list, newest modified file first.
- Bind the local preview server exclusively to `127.0.0.1:8766`; never bind `0.0.0.0`, use a router port-forward, or invoke `tailscale funnel`.
- Do not modify `chapter4_simulation/preview_launcher.py`, existing HTML pages, their launchers, or a separate project's port-3000 startup procedure.
- Permit only `GET` and `HEAD`; never add upload, edit, delete, terminal, directory-listing, or arbitrary-file functionality.
- Resolve every requested resource under the one fixed `chapter4_simulation` directory, reject hidden path components and traversal before opening a file, and allow only the explicit static extension allowlist below.
- Give HTML links a modification-time version query and send `Cache-Control: no-store`; no page is pushed or auto-opened when a new HTML appears.
- Browser state is device-local: this is ordinary web access, not remote desktop, input mirroring, or browser-tab synchronization.
- Before every Serve mutation obtain `tailscale serve status --json`; never call `tailscale serve reset`, `set-config --all`, `clear`, or a configuration command that overwrites an unverified listener.
- Treat an occupied, funnelled, malformed, or externally changed `443`/`8443` listener as a conflict. Leave both existing Serve configuration and the local server untouched, then report the exact port.
- Do not add a Windows service, startup item, task scheduler entry, registry entry, or any other boot-time behavior. The user starts it by asking Codex after boot.
- All Tailscale CLI unit tests use an injected fake command runner. Only the final manual acceptance performs real Serve commands, after explicit approval for that reversible private-network configuration.

## File Structure

| File | Responsibility |
| --- | --- |
| `chapter4_simulation/private_preview_server.py` | Fixed-root read-only HTTP service, index/status payload generation, caching policy, local health probe, and background server command construction. |
| `chapter4_simulation/remote_preview.py` | Tailscale Serve JSON inspection, port-conflict decision, runtime ownership record, safe start/stop orchestration, and the `start`/`stop` CLI. |
| `chapter4_simulation/.remote_preview_runtime/.gitignore` | Keeps only the directory marker in Git while ignoring local PID/token/stop-request records. |
| `chapter4_simulation/tests/test_private_preview_server.py` | HTTP-level regression tests for listing, paths, methods, cache policy, status and host-derived 3000 URL. |
| `chapter4_simulation/tests/test_remote_preview.py` | Pure mocked tests for Serve status parsing, guarded command construction, rollback, and targeted stop behavior. |
| `chapter4_simulation/远程预览使用说明.md` | Short Chinese usage and fault guide, including the stable mobile URL printed by the controller. |

The runtime directory is deliberately a hidden child of `chapter4_simulation`, and the server rejects every requested path component beginning with `.`. Therefore its local stop token can never be read through the Tailscale page. Its `.gitignore` contains exactly:

```gitignore
*
!.gitignore
```

---

### Task 1: Implement the narrow, read-only local preview server

**Files:**
- Create: `chapter4_simulation/private_preview_server.py`
- Create: `chapter4_simulation/tests/test_private_preview_server.py`

**Interfaces:**
- Consumes: a `Path` source root supplied only by tests; production `main()` fixes it to `Path(__file__).resolve().parent`.
- Produces: `scan_html_pages(source_root: Path) -> list[PreviewPage]`, `build_status_payload(source_root: Path, host_header: str) -> dict[str, object]`, `create_preview_server(source_root: Path, port: int = DEFAULT_PORT) -> ThreadingHTTPServer`, `healthcheck(url: str, timeout: float = 0.5) -> bool`, and `build_server_command(python_executable: str | Path, port: int = DEFAULT_PORT) -> list[str]`.
- Used by Task 2: `DEFAULT_HOST == "127.0.0.1"`, `DEFAULT_PORT == 8766`, `SERVER_MARKER`, `healthcheck`, and `build_server_command`.

- [ ] **Step 1: Write the failing page-discovery and URL tests**

Create `test_private_preview_server.py` with a temporary source root and write these exact behavior checks. Set file mtimes with `os.utime`, so ordering is a real observable contract rather than an implementation detail.

```python
def test_scan_lists_only_top_level_html_newest_first(self) -> None:
    (self.root / "older.html").write_text("old", encoding="utf-8")
    (self.root / "newer.html").write_text("new", encoding="utf-8")
    (self.root / "ignored.htm").write_text("no", encoding="utf-8")
    (self.root / "nested").mkdir()
    (self.root / "nested" / "hidden.html").write_text("no", encoding="utf-8")
    os.utime(self.root / "older.html", (10, 10))
    os.utime(self.root / "newer.html", (20, 20))

    pages = scan_html_pages(self.root)

    self.assertEqual([page.name for page in pages], ["newer.html", "older.html"])
    self.assertEqual(pages[0].url, "/html/newer.html?v=20000000000")

def test_development_url_uses_only_a_valid_current_host(self) -> None:
    self.assertEqual(
        development_url_for_host("uav-pc.example.ts.net:443"),
        "https://uav-pc.example.ts.net:8443/",
    )
    self.assertIsNone(development_url_for_host("bad host/<script>"))
```

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `python -B -m unittest chapter4_simulation.tests.test_private_preview_server -v`

Expected: import failure for `chapter4_simulation.private_preview_server`, because the new module does not exist yet.

- [ ] **Step 3: Add the fixed-root model and pure helpers**

Implement a frozen `PreviewPage` dataclass with `name: str`, `mtime_ns: int`, `modified_label: str`, and `url: str`. Only direct children satisfying all of `is_file()`, `not is_symlink()`, and `suffix.lower() == ".html"` become pages. Sort by `(-mtime_ns, name.casefold())`; use the full `mtime_ns` as the `v` value so a same-second rewrite still receives a new URL.

Use this exact extension set for request-time static resources, not for page discovery:

```python
ALLOWED_SUFFIXES = {
    ".html", ".css", ".js", ".json", ".svg", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".avif", ".ico", ".woff", ".woff2", ".ttf", ".otf", ".eot",
}
```

Implement `development_url_for_host()` by removing only a final numeric `:port`, accepting hostnames matching `^[A-Za-z0-9][A-Za-z0-9.-]*$`, and returning `None` otherwise. Escape every displayed filename and URL with `html.escape(..., quote=True)` before placing it in HTML.

- [ ] **Step 4: Run the focused test to verify the helpers pass**

Run: `python -B -m unittest chapter4_simulation.tests.test_private_preview_server.PreviewServerTests.test_scan_lists_only_top_level_html_newest_first chapter4_simulation.tests.test_private_preview_server.PreviewServerTests.test_development_url_uses_only_a_valid_current_host -v`

Expected: both tests pass.

- [ ] **Step 5: Add failing HTTP boundary tests**

Start `create_preview_server(self.root, port=0)` in a daemon thread and use `http.client.HTTPConnection` in the tests. Add these exact assertions:

```python
def test_http_server_has_no_directory_escape_or_write_route(self) -> None:
    (self.root / "safe.html").write_text("<h1>safe</h1>", encoding="utf-8")
    (self.root / "style.css").write_text("body{}", encoding="utf-8")
    (self.root / "private.py").write_text("secret", encoding="utf-8")
    (self.root / ".env").write_text("secret", encoding="utf-8")

    self.assertEqual(self.request("GET", "/html/safe.html").status, 200)
    css = self.request("GET", "/html/style.css")
    self.assertEqual(css.status, 200)
    self.assertEqual(css.getheader("Cache-Control"), "no-store")
    self.assertEqual(self.request("GET", "/html/%2e%2e/private.py").status, 403)
    self.assertEqual(self.request("GET", "/html/private.py").status, 403)
    self.assertEqual(self.request("GET", "/html/.env").status, 403)
    self.assertEqual(self.request("POST", "/").status, 405)

def test_status_and_index_show_latest_without_auto_navigation(self) -> None:
    (self.root / "page.html").write_text("<h1>page</h1>", encoding="utf-8")
    status = self.request("GET", "/status", host="uav.example.ts.net")
    body = json.loads(status.read().decode("utf-8"))
    self.assertEqual(body["pages"][0]["name"], "page.html")
    self.assertEqual(body["development"]["url"], "https://uav.example.ts.net:8443/")
    index = self.request("GET", "/").read().decode("utf-8")
    self.assertIn('id="private-preview-marker"', index)
    self.assertIn("fetch('/status')", index)
    self.assertNotIn("window.location =", index)
```

Also add a `HEAD /html/safe.html` assertion for status `200` and an empty response body, and a mocked `http.client.HTTPConnection` test proving `healthcheck()` accepts the marker only from the root page.

- [ ] **Step 6: Run the boundary tests to verify they fail**

Run: `python -B -m unittest chapter4_simulation.tests.test_private_preview_server -v`

Expected: failures until routing, headers, JSON status, and method handling are implemented.

- [ ] **Step 7: Implement the HTTP handler and background-server helpers**

Implement a handler factory closed over `source_root.resolve()` with these routes only:

```text
GET or HEAD /                 -> rendered index, status 200
GET or HEAD /status           -> JSON payload, status 200
GET or HEAD /html/<resource> -> a valid allowed file, status 200
any other GET/HEAD route     -> 404
any non-GET/HEAD method      -> 405 with Allow: GET, HEAD
```

For `/html/<resource>`, first percent-decode it, reject an empty name, backslash, a leading slash, any `""`, `"."`, `".."`, or dot-prefixed component, and any suffix outside `ALLOWED_SUFFIXES`. Then resolve the candidate with `strict=True`, require `resolved.is_relative_to(source_root)` and `resolved.is_file()`, and only then read it as bytes. Return `403` for a forbidden route and `404` only for an absent valid-looking file. Send `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and a MIME type derived from `mimetypes.guess_type` for every successful response.

Render the index from the same `build_status_payload()` used by `/status`. Its small inline script polls `/status` every five seconds and replaces only the page list and port-3000 card; it never writes `window.location`, opens a page, or touches an existing page's controls. `probe_port_3000()` must make an HTTP GET to `127.0.0.1:3000/` with a 0.5-second timeout and report `online=True` only when it receives an HTTP response; it must never start that service.

Add:

```python
def build_server_command(python_executable: str | Path, port: int = DEFAULT_PORT) -> list[str]:
    return [str(python_executable), "-B", "-m", "chapter4_simulation.private_preview_server", "--port", str(port)]
```

`main()` accepts only `--port` and an internal `--runtime-dir` used by Task 2, validates `1 <= port <= 65535`, constructs `ThreadingHTTPServer(("127.0.0.1", port), handler)`, sets `daemon_threads = True`, and calls `serve_forever()`. It must reject a directory argument and never allow a source directory outside its own `chapter4_simulation` folder.

- [ ] **Step 8: Run all local-server tests and a loopback smoke check**

Run:

```text
python -B -m unittest chapter4_simulation.tests.test_private_preview_server -v
python -B -m chapter4_simulation.private_preview_server --port 8766
```

In a second terminal while the server is running, run `Invoke-WebRequest http://127.0.0.1:8766/status -UseBasicParsing` and verify the response lists only the approved top-level HTML pages. Stop it with `Ctrl+C`; do not configure Tailscale in this task.

Expected: all unit tests pass; HTTP status is `200`; no interface listens beyond `127.0.0.1`.

- [ ] **Step 9: Commit the isolated server task**

```text
git add chapter4_simulation/private_preview_server.py chapter4_simulation/tests/test_private_preview_server.py
git commit -m "feat: add private preview server"
```

---

### Task 2: Implement guarded Tailscale Serve lifecycle control

**Files:**
- Create: `chapter4_simulation/remote_preview.py`
- Create: `chapter4_simulation/tests/test_remote_preview.py`
- Create: `chapter4_simulation/.remote_preview_runtime/.gitignore`

**Interfaces:**
- Consumes: Task 1's `DEFAULT_HOST`, `DEFAULT_PORT`, `build_server_command`, `healthcheck`, and `SERVER_MARKER`.
- Produces: `classify_listener(status: Mapping[str, object], port: int, target: str) -> ListenerState`, `start_remote_preview(project_root: Path, runner: CommandRunner, process_factory: ProcessFactory) -> PreviewEndpoints`, `stop_remote_preview(project_root: Path, runner: CommandRunner) -> PreviewEndpoints`, and `main(argv: Sequence[str] | None = None) -> int`.
- Used by Task 3: controller CLI output exposes the fixed `https://<tailnet-name>/` root URL and a predictable error message.

- [ ] **Step 1: Write failing status-parsing and conflict tests without Tailscale**

Use the following fixture, returned by the fake runner for `tailscale serve status --json`:

```python
EMPTY_STATUS = {"TCP": {}, "Web": {}, "Funnel": {}}
OWNED_STATUS = {
    "TCP": {},
    "Web": {
        "uav-pc.tailnet.ts.net:443": {
            "Handlers": {"/": {"Proxy": "http://127.0.0.1:8766"}}
        },
        "uav-pc.tailnet.ts.net:8443": {
            "Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}
        },
    },
    "Funnel": {},
}
```

Add the following tests exactly, plus a funnel-at-443 variant whose `"Funnel"` has `{"uav-pc.tailnet.ts.net:443": True}`:

```python
def test_classify_listener_accepts_only_the_exact_private_proxy(self) -> None:
    self.assertEqual(classify_listener(EMPTY_STATUS, 443, "http://127.0.0.1:8766"), ListenerState.EMPTY)
    self.assertEqual(classify_listener(OWNED_STATUS, 443, "http://127.0.0.1:8766"), ListenerState.OWNED)
    changed = copy.deepcopy(OWNED_STATUS)
    changed["Web"]["uav-pc.tailnet.ts.net:443"]["Handlers"]["/"]["Proxy"] = "http://127.0.0.1:9999"
    self.assertEqual(classify_listener(changed, 443, "http://127.0.0.1:8766"), ListenerState.CONFLICT)

def test_start_refuses_a_conflict_before_launching_process_or_mutating_serve(self) -> None:
    runner = FakeRunner(statuses=[conflict_on_443_status])
    process_factory = Mock(side_effect=AssertionError("local server must not start"))

    with self.assertRaisesRegex(RemotePreviewConflict, "443"):
        start_remote_preview(self.project_root, runner=runner, process_factory=process_factory)

    self.assertEqual(runner.mutation_commands, [])
    process_factory.assert_not_called()
```

- [ ] **Step 2: Run the focused controller test to verify it fails**

Run: `python -B -m unittest chapter4_simulation.tests.test_remote_preview -v`

Expected: import failure for `chapter4_simulation.remote_preview`.

- [ ] **Step 3: Implement safe status parsing and command construction**

Define:

```python
class ListenerState(enum.Enum):
    EMPTY = "empty"
    OWNED = "owned"
    CONFLICT = "conflict"

PREVIEW_TARGET = "http://127.0.0.1:8766"
DEVELOPMENT_TARGET = "http://127.0.0.1:3000"
PREVIEW_PORT = 443
DEVELOPMENT_PORT = 8443
```

Read status exclusively through an injected `runner(command: list[str]) -> subprocess.CompletedProcess[str]`; production wraps `subprocess.run(command, capture_output=True, text=True, check=False, creationflags=CREATE_NO_WINDOW)`. Require a zero exit code and a JSON object. Convert an access-denied or malformed-JSON failure into `RemotePreviewError` with a Chinese message explaining that Codex needs permission to query the local Tailscale service; never treat it as empty configuration.

`classify_listener()` scans `status["Web"]` entries whose host key ends in the requested numeric port. It returns `OWNED` only when there is exactly one handler map and it is exactly `{"/": {"Proxy": target}}`; it returns `CONFLICT` for any other handler, duplicate host key, invalid structure, or any `status["Funnel"]` entry at that port. It returns `EMPTY` only when neither Web nor Funnel contains the port. This conservative parsing is what prevents removal of someone else's configuration.

Use only these mutation command builders:

```python
def serve_add_command(tailscale: str, port: int, target: str) -> list[str]:
    return [tailscale, "serve", "--bg", f"--https={port}", target]

def serve_off_command(tailscale: str, port: int) -> list[str]:
    return [tailscale, "serve", f"--https={port}", "off"]
```

There must be no command builder containing `funnel`, `reset`, `clear`, `set-config`, `--all`, `0.0.0.0`, or a shell string. Locate the executable by checking installed `C:\Apps\Tailscale\tailscale.exe`, then `C:\Program Files\Tailscale\tailscale.exe`, then `shutil.which("tailscale")`; if absent, raise an error without starting the local server.

- [ ] **Step 4: Run parsing and conflict tests**

Run: `python -B -m unittest chapter4_simulation.tests.test_remote_preview.RemotePreviewTests.test_classify_listener_accepts_only_the_exact_private_proxy chapter4_simulation.tests.test_remote_preview.RemotePreviewTests.test_start_refuses_a_conflict_before_launching_process_or_mutating_serve -v`

Expected: both tests pass, proving the controller fails closed before any process or Serve mutation.

- [ ] **Step 5: Add failing lifecycle, rollback, and targeted-stop tests**

The fake runner returns fresh JSON after every configured mutation. Add these tests:

```python
def test_start_configures_only_empty_expected_https_ports(self) -> None:
    runner = FakeRunner(statuses=[EMPTY_STATUS, OWNED_STATUS])
    info = start_remote_preview(self.project_root, runner=runner, process_factory=self.live_process_factory)

    self.assertEqual(info.home_url, "https://uav-pc.tailnet.ts.net/")
    self.assertEqual(
        runner.mutation_commands,
        [
            [self.tailscale, "serve", "--bg", "--https=443", "http://127.0.0.1:8766"],
            [self.tailscale, "serve", "--bg", "--https=8443", "http://127.0.0.1:3000"],
        ],
    )

def test_start_rolls_back_only_its_443_listener_when_8443_setup_fails(self) -> None:
    runner = FakeRunner(statuses=[EMPTY_STATUS, status_with_only_owned_443], fail_on_https_port=8443)

    with self.assertRaises(RemotePreviewError):
        start_remote_preview(self.project_root, runner=runner, process_factory=self.live_process_factory)

    self.assertIn([self.tailscale, "serve", "--https=443", "off"], runner.mutation_commands)
    self.assertNotIn([self.tailscale, "serve", "reset"], runner.all_commands)

def test_stop_refuses_externally_changed_listener_and_does_not_clear_either_port(self) -> None:
    self.write_valid_runtime_state()
    runner = FakeRunner(statuses=[status_with_changed_8443])

    with self.assertRaisesRegex(RemotePreviewConflict, "8443"):
        stop_remote_preview(self.project_root, runner=runner)

    self.assertEqual(runner.mutation_commands, [])
```

Add a successful-stop test that writes a valid runtime state, supplies `OWNED_STATUS`, and asserts the two exact targeted commands appear in reverse order: `--https=8443 off`, then `--https=443 off`.

- [ ] **Step 6: Run the new lifecycle tests to verify they fail**

Run: `python -B -m unittest chapter4_simulation.tests.test_remote_preview -v`

Expected: failures for missing runtime ownership, local-server startup, rollback, and stop orchestration.

- [ ] **Step 7: Implement runtime ownership and lifecycle orchestration**

Create `chapter4_simulation/.remote_preview_runtime/.gitignore` exactly as specified above. Store `state.json` and `stop-request.json` only in that directory. `state.json` has the fields below and is parsed strictly before any stop action:

```json
{
  "schema": 1,
  "owner": "codex-private-remote-preview",
  "stop_token": "random-url-safe-token",
  "preview_target": "http://127.0.0.1:8766",
  "development_target": "http://127.0.0.1:3000"
}
```

`start_remote_preview()` must follow this exact order:

1. Locate Tailscale, fetch `serve status --json`, classify both ports, and immediately raise on `CONFLICT`.
2. If either port is `OWNED`, require the valid state above before regarding it as this controller's prior setup; otherwise raise a conflict rather than claiming ownership.
3. Create or validate `state.json` with `secrets.token_urlsafe(32)` before spawning the server; stale `stop-request.json` is removed only after its value is validated as a prior local token.
4. Reuse a healthy local server only when Task 1's `healthcheck("http://127.0.0.1:8766/")` sees `SERVER_MARKER`; otherwise start it detached with Task 1's module command plus `--runtime-dir <fixed runtime directory>`, no visible window, `stdin/stdout/stderr` set to `DEVNULL`, and a ten-second healthcheck deadline.
5. For each currently `EMPTY` port, call exactly `serve_add_command(...)`, first `443`, then `8443`; then re-read status and require both ports to be `OWNED`.
6. If any mutation after the first one fails, re-read status and call `serve_off_command` only for a port still classified `OWNED`; request graceful shutdown only for the local server created by this invocation; preserve any conflicting configuration.
7. Return `PreviewEndpoints(home_url, development_url)` by extracting the host associated with the owned `:443` Web entry. `home_url` is `https://<host>/`; `development_url` is `https://<host>:8443/`.

Extend Task 1's server `main()` to accept `--runtime-dir` only as an internal controller argument. It resolves that directory to the fixed hidden runtime directory under its own source root and rejects any different value. Between `serve_forever` polling intervals it checks `stop-request.json`; it exits only when its JSON `token` exactly equals `state.json`'s token. This control channel is a local file, never an HTTP route, so the external service remains GET/HEAD-only.

`stop_remote_preview()` first requires valid `state.json`, re-reads status, and fails with no mutations if either port is `CONFLICT`. It calls `serve_off_command` only for ports still `OWNED`, in order `8443` then `443`, then re-reads status to prove both are `EMPTY`. Finally, if the marker healthcheck still succeeds, it writes `{"token": state["stop_token"]}` to `stop-request.json`, waits at most ten seconds for the marker to disappear, and removes both runtime files only after graceful exit. It must never use `taskkill`, force-kill a PID, or remove a state file while it cannot prove shutdown.

- [ ] **Step 8: Run all mocked controller tests**

Run: `python -B -m unittest chapter4_simulation.tests.test_remote_preview -v`

Expected: all tests pass without requiring Tailscale login, administrator permission, network access, or a real port-3000 server.

- [ ] **Step 9: Commit the isolated lifecycle task**

```text
git add chapter4_simulation/remote_preview.py chapter4_simulation/private_preview_server.py chapter4_simulation/.remote_preview_runtime/.gitignore chapter4_simulation/tests/test_remote_preview.py chapter4_simulation/tests/test_private_preview_server.py
git commit -m "feat: add guarded Tailscale preview control"
```

---

### Task 3: Finish the user-facing command and verify the private workflow

**Files:**
- Create: `chapter4_simulation/远程预览使用说明.md`
- Modify: `chapter4_simulation/remote_preview.py`
- Test: `chapter4_simulation/tests/test_remote_preview.py`
- Test: `chapter4_simulation/tests/test_private_preview_server.py`

**Interfaces:**
- Consumes: Task 2's `start_remote_preview`, `stop_remote_preview`, `PreviewEndpoints`, `RemotePreviewConflict`, and `RemotePreviewError`.
- Produces: command-line contract `python -B -m chapter4_simulation.remote_preview start|stop`, concise Chinese messages, and a documented mobile workflow.
- User contract: after asking Codex to start it, Safari opens the one printed `https://<computer-name>.<tailnet>.ts.net/` URL; the same page lists the Chapter 4 HTML files and independently exposes `:8443` when the other project has started port 3000.

- [ ] **Step 1: Write failing CLI-output tests**

Add controller-main tests with mocked `start_remote_preview` and `stop_remote_preview`:

```python
def test_main_start_prints_one_mobile_home_url_and_never_starts_port_3000(self) -> None:
    endpoints = PreviewEndpoints(
        home_url="https://uav-pc.tailnet.ts.net/",
        development_url="https://uav-pc.tailnet.ts.net:8443/",
    )
    with patch("chapter4_simulation.remote_preview.start_remote_preview", return_value=endpoints) as start:
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(main(["start"]), 0)

    self.assertIn(endpoints.home_url, output.getvalue())
    self.assertIn("3000", output.getvalue())
    start.assert_called_once()

def test_main_stop_reports_a_conflict_without_claiming_success(self) -> None:
    with patch(
        "chapter4_simulation.remote_preview.stop_remote_preview",
        side_effect=RemotePreviewConflict("8443 已被其他 Serve 配置使用"),
    ):
        with patch("sys.stderr", new_callable=io.StringIO) as error:
            self.assertEqual(main(["stop"]), 1)

    self.assertIn("8443", error.getvalue())
    self.assertNotIn("已关闭", error.getvalue())
```

- [ ] **Step 2: Run the CLI test to verify it fails**

Run: `python -B -m unittest chapter4_simulation.tests.test_remote_preview.RemotePreviewTests.test_main_start_prints_one_mobile_home_url_and_never_starts_port_3000 chapter4_simulation.tests.test_remote_preview.RemotePreviewTests.test_main_stop_reports_a_conflict_without_claiming_success -v`

Expected: failures until `main()` parses the commands and formats the result.

- [ ] **Step 3: Implement the minimal CLI and Chinese user guide**

`main()` accepts exactly one positional value, `start` or `stop`; any other input prints `用法：python -B -m chapter4_simulation.remote_preview start|stop` and returns `2`. On `start`, print three lines:

```text
远程预览入口已启动。
手机/iPad Safari 固定入口：https://<tailnet-host>/
3000 开发网页入口：https://<tailnet-host>:8443/ （其所属项目启动后可访问）
```

On a controller error, print the actual port or permission problem to `stderr` and return `1`; do not say that a URL is available. The guide must state, in plain Chinese:

1. After a reboot, tell Codex “启动远程预览入口”; no computer auto-start is configured.
2. On iPhone/iPad, ensure the Tailscale app is connected, open the saved homepage URL in Safari, and choose a page yourself; new pages appear on a later homepage refresh and do not interrupt an open preview.
3. The homepage is the source for `chapter4_simulation/*.html`; its `3000 开发网页` card becomes available only when its other project starts localhost port 3000.
4. Devices do not share playback or button state; this is not a remote-desktop session.
5. Ask Codex to “关闭远程预览入口” when desired. If a conflict is reported, do not retry with reset or change Tailscale settings manually; report the message so the configuration can be inspected safely.

- [ ] **Step 4: Run all focused feature tests**

Run:

```text
python -B -m unittest chapter4_simulation.tests.test_private_preview_server -v
python -B -m unittest chapter4_simulation.tests.test_remote_preview -v
```

Expected: every new test passes, all Tailscale command calls in the test output are fake/injected, and no existing launcher test has been modified.

- [ ] **Step 5: Run the existing adjacent regression test**

Run:

```text
python -B -m unittest chapter4_simulation.tests.test_preview_launcher -v
python -B -m unittest discover -s chapter4_simulation/tests -p "test_*.py" -v
```

Expected: the existing Task 2 launcher continues to bind its unchanged loopback port `8765`; the full Chapter 4 suite passes before any mobile claim is made.

- [ ] **Step 6: Perform the explicit, reversible real-device acceptance**

Only after the user authorizes the real private Tailscale configuration, execute:

```text
python -B -m chapter4_simulation.remote_preview start
```

First capture `tailscale serve status --json` and verify `443`/`8443` were empty or were the controller's exact recorded routes. Then check all of the following:

1. `http://127.0.0.1:8766/status` returns `200`, lists only top-level Chapter 4 HTML, and reports port 3000 offline until a legitimate local service is started.
2. `tailscale serve status --json` has no Funnel entry and only `443 → http://127.0.0.1:8766` plus `8443 → http://127.0.0.1:3000` for this feature.
3. On the computer, load the printed HTTPS homepage and one HTML page.
4. On iPhone and iPad using cellular or non-local Wi-Fi with Tailscale connected, open the saved homepage, load a page, and confirm its controls do not move the computer/iPad page.
5. Rewrite one non-production test HTML in the allowed directory, refresh the homepage, and confirm its new version parameter fetches the updated content; restore the test file afterward rather than modifying the established previews.
6. Start the user's legitimate port-3000 project separately, refresh the homepage card, and open `:8443`; then stop that project and verify the card reverts to `未启动`.
7. Run `python -B -m chapter4_simulation.remote_preview stop`, re-read Serve status, and confirm only the two expected entries are gone while any unrelated Serve entries remain unchanged.

If the first run reports an HTTPS/certificate enablement instruction, the user completes that official Tailscale UI step personally, then reruns the same `start` command. Never work around it with Funnel or router configuration.

- [ ] **Step 7: Commit the guide and integration tests**

```text
git add chapter4_simulation/远程预览使用说明.md chapter4_simulation/remote_preview.py chapter4_simulation/tests/test_remote_preview.py chapter4_simulation/tests/test_private_preview_server.py
git commit -m "docs: add private preview usage guide"
```

## Plan Self-Review

- **Spec coverage:** Task 1 implements the fixed loopback homepage, direct-child HTML ordering, resource allowlist, `GET`/`HEAD`, cache avoidance, 3000 status card, and independent-device user experience. Task 2 implements two private HTTPS routes, status-before-mutation, no-Funnel/no-reset rules, collisions, rollback, and targeted stop. Task 3 implements the plain-language command, no-auto-start workflow, local/Tailscale/mobile acceptance, and shutdown confirmation.
- **Placeholder scan:** The required scan found no unfinished markers or vague implementation instruction. Every file, command, endpoint, port, and expected safety behavior is named.
- **Interface consistency:** Task 1's `DEFAULT_PORT`, `healthcheck`, and `build_server_command` are the only server interfaces Task 2 consumes. Task 2's `start_remote_preview`, `stop_remote_preview`, `PreviewEndpoints`, and exception classes are the only controller interfaces Task 3 consumes. Both tasks use the same `443`, `8443`, `127.0.0.1:8766`, and `127.0.0.1:3000` constants.
