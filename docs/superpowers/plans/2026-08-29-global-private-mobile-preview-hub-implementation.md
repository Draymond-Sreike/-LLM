# Global Private Mobile Preview Hub Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking. The current project instructions override the default recommendation: do not dispatch an internal subagent unless the user explicitly asks for a user-visible implementation task.

**Goal:** Build a visible Windows private-preview hub and an explicit-only Codex Skill so that user-approved static HTML and local development pages can be opened from one Tailscale-only mobile homepage.

**Architecture:** Install a small Python-standard-library application under C:\Users\64183\.codex\mobile-private-preview. Its loopback-only HTTP server renders the persistent registry, its Tailscale controller owns only exact private Serve routes, and its Tkinter window owns the application lifetime. A separate explicit-only user Skill validates an opt-in source, invokes the local registration command, and never starts an unknown project service.

**Tech Stack:** Python 3 standard library, unittest, Tkinter, Tailscale CLI, JSON, Windows loopback networking.

**Spec:** docs/superpowers/specs/2026-08-29-global-private-mobile-preview-hub-design.md

## Global Constraints

- The only mobile homepage is https://liangsir-legion.tailc9e7f7.ts.net/ and it remains Tailnet-only.
- Do not enable Funnel, router port forwarding, VPS relay, public exposure, or an Exit Node.
- Every application listener binds only to 127.0.0.1. Tailscale Serve is the only Tailnet exposure path.
- The home hub must have a visible Tkinter window. Closing it stops the hub and only its verified Serve routes; it must not stop Tailscale or any project-owned service.
- Do not launch npm, pnpm, Python, or other project development commands. A dynamic item is only probed and linked after its project already starts it.
- Register only a user-supplied static file, explicitly approved static directory collection, or loopback origin. Never scan projects, disks, browser tabs, or arbitrary localhost ports.
- Dynamic origins accept only http://127.0.0.1:<port>/ and http://localhost:<port>/ after loopback verification. Reject credentials, paths, queries, fragments, non-loopback hosts, HTTPS, and the hub port.
- Never run tailscale serve reset, clear an unverified path, overwrite an unknown listener, or manage a listener that contains Funnel.
- Preserve the current Chapter 4 configuration only through the explicit migration check described in the spec: 443 -> 127.0.0.1:18766 and 8443 -> 127.0.0.1:3000.
- The existing UAV worktree is dirty. Do not edit existing Chapter 4 preview files, do not reset or clean it, and do not stage unrelated changes.
- The global application root and the user Skill root are outside this worktree. Obtain the required filesystem authorization immediately before first writing there.
- Use test-first development. Every production function is introduced only after the named test fails for the expected missing behavior.
- Do not create a new Git repository in C:\Users\64183\.codex\mobile-private-preview. If that directory later already is a Git repository, commits may contain only files named in the relevant task; otherwise record verified files without initializing Git.
- The personal Skill is explicit-only because the user requires it to run only when directly invoked.

---

## Planned File Structure

~~~text
C:\Users\64183\.codex\mobile-private-preview\
├─ run_mobile_preview.py
├─ mobile_preview\
│  ├─ __init__.py
│  ├─ errors.py
│  ├─ contracts.py
│  ├─ registry.py
│  ├─ sources.py
│  ├─ web.py
│  ├─ dynamic.py
│  ├─ runtime.py
│  ├─ tailscale.py
│  ├─ migration.py
│  ├─ lifecycle.py
│  ├─ window.py
│  └─ cli.py
└─ tests\
   ├─ __init__.py
   ├─ test_registry.py
   ├─ test_sources.py
   ├─ test_web.py
   ├─ test_dynamic.py
   ├─ test_tailscale.py
   ├─ test_migration.py
   ├─ test_lifecycle.py
   ├─ test_window.py
   └─ test_cli.py

C:\Users\64183\.codex\skills\mobile-private-preview\
├─ SKILL.md
└─ agents\openai.yaml
~~~

| File group | Responsibility |
| --- | --- |
| contracts.py and errors.py | Immutable registry, route, state, and error contracts shared by all modules. |
| registry.py and sources.py | Atomic opt-in registry persistence and strict static/dynamic source validation. |
| web.py and dynamic.py | Read-only homepage, safe static-resource resolution, and dynamic-service health cards. |
| tailscale.py, runtime.py, migration.py | Exact Serve ownership checks, recovery state, targeted route changes, and legacy migration qualification. |
| lifecycle.py and window.py | Start, reconcile, and stop orchestration; a visible window owns the hub lifecycle. |
| cli.py and run_mobile_preview.py | Explicit local start/register entrypoints called by the user Skill. |
| tests | Isolated unittest coverage. Tailscale, process creation, and Tkinter are injected or faked; no unit test changes live routes. |
| user Skill | Cross-project explicit invocation instructions and UI metadata only; it contains no project-specific source path. |

## Task 1: Create the Global Application Skeleton and Registry Contracts

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\__init__.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\errors.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\contracts.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\registry.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\__init__.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_registry.py

**Interfaces:**

- Produces PreviewError, RegistryError, SourceValidationError, ServeConflict, and MigrationConflict from errors.py.
- Produces REGISTRY_SCHEMA = 1, HUB_HTTP_PORT = 18767, HUB_HTTPS_PORT = 443, LEGACY_DYNAMIC_HTTPS_PORT = 8443, DYNAMIC_HTTPS_PORT_START = 8444, StaticCollectionEntry, StaticPageEntry, DynamicOriginEntry, PreviewEntry, Registry, ServeRoute, RuntimeState, HubCard, and HubSnapshot from contracts.py.
- Produces empty_registry(), load_registry(path: Path) -> Registry, write_registry_atomic(path: Path, registry: Registry) -> None, upsert_entry(registry: Registry, entry: PreviewEntry) -> Registry, and RegistryStore(path: Path) with load() -> Registry and write(registry: Registry) -> None from registry.py.
- Registry parsing must return an empty Registry only when the file does not exist. Invalid JSON, an unsupported schema, duplicated ids, duplicated dynamic local ports, or a malformed entry must raise RegistryError and leave the existing file unchanged.

- [ ] **Step 1: Request the narrowly scoped outside-workspace write approval**

State the exact two intended roots before writing: C:\Users\64183\.codex\mobile-private-preview and C:\Users\64183\.codex\skills\mobile-private-preview. Do not create either root until the user or execution environment grants that scoped permission.

- [ ] **Step 2: Write the failing registry-contract tests**

Create tests/test_registry.py with the following behavioral tests before any production module exists:

~~~python
def test_missing_registry_loads_as_empty(self):
    self.assertEqual(load_registry(self.path), empty_registry())

def test_invalid_registry_does_not_get_silently_replaced(self):
    self.path.write_text("{broken", encoding="utf-8")
    with self.assertRaises(RegistryError):
        load_registry(self.path)
    self.assertEqual(self.path.read_text(encoding="utf-8"), "{broken")

def test_atomic_write_replaces_a_complete_valid_document(self):
    registry = empty_registry()
    write_registry_atomic(self.path, registry)
    self.assertEqual(load_registry(self.path), registry)
~~~

- [ ] **Step 3: Run the registry tests to verify RED**

Run from C:\Users\64183\.codex\mobile-private-preview:

~~~powershell
python -B -m unittest tests.test_registry -v
~~~

Expected: import failure because mobile_preview.registry does not exist. Do not proceed if the tests pass or fail for an unrelated Python environment error.

- [ ] **Step 4: Implement the minimum contracts and registry persistence**

Implement dataclasses with explicit JSON conversion methods. Implement write_registry_atomic by writing UTF-8 JSON to a same-directory temporary file, flushing it, and replacing the target with os.replace. Reject unknown entry kinds and unknown keys rather than discarding them.

Use this identity rule in upsert_entry:

~~~python
def entry_identity(entry: PreviewEntry) -> tuple[str, str]:
    if isinstance(entry, DynamicOriginEntry):
        return ("dynamic-origin", entry.local_origin)
    if isinstance(entry, StaticPageEntry):
        return ("static-page", str(entry.page_path))
    return ("static-collection", str(entry.resource_root))
~~~

- [ ] **Step 5: Run the registry tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_registry -v
~~~

Expected: every registry test passes, and no test creates a file outside its TemporaryDirectory.

- [ ] **Step 6: Verify task scope before recording it**

Run:

~~~powershell
Get-ChildItem -LiteralPath C:\Users\64183\.codex\mobile-private-preview -Recurse -File | Select-Object FullName
~~~

Confirm that only the six files named in this task exist. If the global root is already a Git repository, stage only those files and commit with message feat: add preview registry contracts. If it is not a repository, do not run git init.

## Task 2: Validate Opt-In Static Sources and Loopback Origins

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\sources.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_sources.py
- Modify: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\contracts.py

**Interfaces:**

- Consumes StaticCollectionEntry, StaticPageEntry, DynamicOriginEntry, SourceValidationError, HUB_HTTPS_PORT, and the registry entry identity rule.
- Produces validate_static_collection(root: Path) -> Path.
- Produces validate_static_page(page: Path, resource_root: Path | None) -> tuple[Path, Path, PurePosixPath].
- Produces parse_loopback_origin(text: str, forbidden_ports: Collection[int]) -> tuple[str, int].
- Produces build_static_collection(label: str, root: Path, entry_id: str) -> StaticCollectionEntry, build_static_page(label: str, page: Path, resource_root: Path | None, entry_id: str) -> StaticPageEntry, and build_dynamic_origin(label: str, text: str, https_port: int, entry_id: str) -> DynamicOriginEntry.

- [ ] **Step 1: Write failing source-validation tests**

Create tests/test_sources.py with fixtures that contain one normal HTML page, a nested CSS file, a Python file, and a hidden file. Cover these exact cases:

~~~python
def test_static_page_defaults_its_resource_root_to_parent(self):
    page, root, relative = validate_static_page(self.page, None)
    self.assertEqual(root, self.page.parent.resolve())
    self.assertEqual(relative.as_posix(), "report.html")

def test_static_page_rejects_a_page_outside_the_explicit_resource_root(self):
    with self.assertRaises(SourceValidationError):
        validate_static_page(self.page, self.other_directory)

def test_loopback_origin_accepts_only_root_http_loopback_urls(self):
    self.assertEqual(
        parse_loopback_origin("http://127.0.0.1:5173/", {18767}),
        ("127.0.0.1", 5173),
    )

def test_loopback_origin_rejects_network_proxy_shapes(self):
    for value in (
        "https://127.0.0.1:5173/",
        "http://192.168.1.3:5173/",
        "http://example.test:5173/",
        "http://user:pass@127.0.0.1:5173/",
        "http://127.0.0.1:5173/app",
        "http://127.0.0.1:5173/?x=1",
    ):
        with self.subTest(value=value):
            with self.assertRaises(SourceValidationError):
                parse_loopback_origin(value, {18767})
~~~

Add a Windows reparse-point unit test by injecting a lstat result whose st_file_attributes contains stat.FILE_ATTRIBUTE_REPARSE_POINT; no test may require creating a real junction or symlink.

- [ ] **Step 2: Run source tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_sources -v
~~~

Expected: import failure because mobile_preview.sources does not exist.

- [ ] **Step 3: Implement path and URL checks**

Implement a helper that inspects every path segment from resource_root through the requested page or asset using lstat. Reject reparse points, symbolic links, hidden names, relative path escape, non-files, and a resource root that is not an existing directory.

Parse origins through urllib.parse.urlsplit. Require scheme http, an empty username/password/query/fragment, path exactly slash, and an explicit numeric port. For localhost, resolve locally and accept only if every returned address is loopback; store the validated host spelling with the port. Reject all forbidden ports, including the final hub HTTP port.

- [ ] **Step 4: Run source tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_sources -v
~~~

Expected: all allow and reject cases pass, including the injected reparse-point case.

- [ ] **Step 5: Run the combined early regression**

Run:

~~~powershell
python -B -m unittest tests.test_registry tests.test_sources -v
~~~

Expected: all tests pass. If the global root is a pre-existing Git repository, commit only sources.py, contracts.py, and test_sources.py with message feat: validate preview sources.

## Task 3: Serve Registered Static HTML Through a Read-Only Loopback Hub

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\web.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_web.py

**Interfaces:**

- Consumes Registry, StaticCollectionEntry, StaticPageEntry, HubCard, SourceValidationError, and the path-validation helpers.
- Produces scan_static_entries(registry: Registry) -> tuple[HubCard, ...].
- Produces resolve_static_resource(registry: Registry, entry_id: str, encoded_path: str) -> Path.
- Produces render_index_html(cards: Sequence[HubCard]) -> bytes.
- Produces create_hub_server(registry_loader: Callable[[], Registry], dynamic_status_provider: Callable[[Registry], Mapping[str, str]], host: str = "127.0.0.1", port: int = 18767) -> ThreadingHTTPServer.
- The server accepts only GET and HEAD. It provides slash, status, and static/<entry-id>/<relative-path>; all write methods return 405.

- [ ] **Step 1: Write failing HTTP behavior tests**

Create tests/test_web.py using a temporary registry and an ephemeral loopback port. Add tests for:

~~~python
def test_collection_lists_only_top_level_html_newest_first(self):
    cards = scan_static_entries(self.registry)
    self.assertEqual([card.title for card in cards], ["new.html", "old.html"])
    self.assertNotIn("nested.html", [card.title for card in cards])

def test_static_page_keeps_relative_asset_paths_inside_its_registered_root(self):
    response = self.request("/static/page-one/assets/report.css")
    self.assertEqual(response.status, 200)
    self.assertIn("text/css", response.getheader("Content-Type"))

def test_static_route_rejects_escape_and_non_whitelisted_files(self):
    for route in (
        "/static/page-one/../secret.txt",
        "/static/page-one/.env",
        "/static/page-one/source.py",
        "/static/page-one/%5cwindows%5csystem.ini",
    ):
        with self.subTest(route=route):
            self.assertEqual(self.request(route).status, 403)
~~~

Also assert Cache-Control equals no-store, X-Content-Type-Options equals nosniff, and POST returns 405 with Allow: GET, HEAD.

- [ ] **Step 2: Run web tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_web -v
~~~

Expected: import failure because mobile_preview.web does not exist.

- [ ] **Step 3: Implement the restricted HTTP server**

Implement a ThreadingHTTPServer bound exclusively to 127.0.0.1. Re-read the registry on every status or page request so a registration becomes visible without a browser-write endpoint. Generate virtual URLs only; never render an absolute local disk path into HTML or JSON.

For a static collection, enumerate only direct .html children and sort by descending mtime then case-folded name. For a static page, expose its registered relative page path. Use html.escape for server-rendered text and DOM creation with textContent for client refreshes.

- [ ] **Step 4: Run web tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_web -v
~~~

Expected: static pages and allowed assets return 200; every listed forbidden request returns the asserted status.

- [ ] **Step 5: Run full tests through Task 3**

Run:

~~~powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
~~~

Expected: every registry, source, and web test passes. If a pre-existing global Git repository exists, commit only web.py and test_web.py with message feat: add readonly preview hub server.

## Task 4: Add Dynamic Service Cards and Stable Private-Port Allocation

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\dynamic.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_dynamic.py
- Modify: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\web.py
- Modify: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\registry.py

**Interfaces:**

- Consumes DynamicOriginEntry, Registry, HubCard, DYNAMIC_HTTPS_PORT_START, and parse_loopback_origin.
- Produces probe_dynamic_origin(entry: DynamicOriginEntry, timeout_seconds: float = 0.75) -> str, returning exactly online, responding-error, or offline.
- Produces allocate_dynamic_https_port(registry: Registry, occupied_https_ports: Collection[int]) -> int.
- Produces dynamic_url_for_host(host_header: str, private_https_port: int) -> str | None.
- HubCard gains state, detail, and optional open_url fields. An offline dynamic item has no open_url; an online or responding-error item has a private HTTPS link.

- [ ] **Step 1: Write failing dynamic-card tests**

Create tests/test_dynamic.py with an in-process HTTP fixture and these tests:

~~~python
def test_port_allocator_keeps_8443_for_migrated_3000_and_uses_8444_next(self):
    self.assertEqual(allocate_dynamic_https_port(self.registry, {443, 8443}), 8444)

def test_port_allocator_skips_registry_and_live_serve_collisions(self):
    self.assertEqual(
        allocate_dynamic_https_port(self.registry, {443, 8443, 8444, 8446}),
        8445,
    )

def test_offline_dynamic_card_has_no_open_link(self):
    card = self.render_card_with_probe("offline")
    self.assertIsNone(card.open_url)
    self.assertEqual(card.state, "未启动")

def test_dynamic_url_uses_the_current_tailnet_host_not_a_disk_path(self):
    self.assertEqual(
        dynamic_url_for_host("liangsir-legion.tailc9e7f7.ts.net", 8444),
        "https://liangsir-legion.tailc9e7f7.ts.net:8444/",
    )
~~~

- [ ] **Step 2: Run dynamic tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_dynamic -v
~~~

Expected: import failure because mobile_preview.dynamic does not exist.

- [ ] **Step 3: Implement health and card behavior**

Probe the origin with a short HTTP request to slash. A completed HTTP response with status 200 through 399 returns online; any other received HTTP response returns responding-error; a connection, timeout, or protocol failure returns offline. The probe must never issue POST, write a file, or start a process.

Allocate the lowest free port at or above 8444 after excluding Registry dynamic ports and every live Tailscale Web listener. Validate host headers against a hostname-only pattern before forming a link.

- [ ] **Step 4: Run dynamic tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_dynamic -v
~~~

Expected: all dynamic states, port choices, and generated URLs match exact assertions.

- [ ] **Step 5: Verify homepage regression**

Run:

~~~powershell
python -B -m unittest tests.test_web tests.test_dynamic -v
~~~

Expected: the homepage renders static and dynamic cards without exposing offline links. If a pre-existing global Git repository exists, commit only dynamic.py, registry.py, web.py, and test_dynamic.py with message feat: show dynamic preview cards.

## Task 5: Implement Tailscale Serve Ownership, Runtime Recovery, and Legacy Qualification

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\runtime.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\tailscale.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\migration.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_tailscale.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_migration.py

**Interfaces:**

- Produces TailscaleController(tailscale_path: str, runner: CommandRunner) with status() -> dict[str, object], add_private_proxy(https_port: int, target: str) -> None, remove_private_proxy(https_port: int) -> None, and stop_owned_routes(runtime: RuntimeState) -> None.
- Produces read_serve_status(tailscale_path: str, runner: CommandRunner) -> dict[str, object].
- Produces classify_listener(status: Mapping[str, object], https_port: int, target: str) -> ListenerState where values are EMPTY, OWNED, or CONFLICT.
- Produces add_private_proxy(tailscale_path: str, https_port: int, target: str, runner: CommandRunner) -> None and remove_private_proxy(tailscale_path: str, https_port: int, runner: CommandRunner) -> None.
- Produces RuntimeStore.load(path: Path) -> RuntimeState | None, RuntimeStore.write(path: Path, state: RuntimeState) -> None, and RuntimeStore.clear(path: Path) -> None.
- Produces qualify_legacy_migration(status: Mapping[str, object], legacy_state: Mapping[str, object] | None) -> LegacyMigrationPlan.
- A route is owned only when the runtime record and current Serve handler both exactly match the same root Proxy target. A listener with Funnel is always CONFLICT.

- [ ] **Step 1: Write failing Tailscale ownership tests**

Create a fake runner that returns queued status JSON and records commands. Add these exact assertions:

~~~python
def test_foreign_listener_or_funnel_blocks_all_mutations(self):
    with self.assertRaises(ServeConflict):
        self.controller.reconcile(self.foreign_or_funnel_status)
    self.assertEqual(self.runner.mutation_commands, [])

def test_private_route_commands_are_targeted_and_never_reset(self):
    self.controller.add_private_proxy(8444, "http://127.0.0.1:5173")
    self.assertEqual(
        self.runner.mutation_commands[-1][-3:],
        ["--bg", "--https=8444", "http://127.0.0.1:5173"],
    )
    self.assertFalse(any("reset" in command for command in self.runner.all_commands))

def test_stop_leaves_an_externally_changed_listener_untouched(self):
    with self.assertRaises(ServeConflict):
        self.controller.stop_owned_routes()
    self.assertEqual(self.runner.mutation_commands, [])
~~~

In tests/test_migration.py, require a valid legacy owner record with the exact existing targets. Any missing or malformed legacy record must make qualify_legacy_migration raise MigrationConflict before a mutation command is recorded.

- [ ] **Step 2: Run Serve and migration tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_tailscale tests.test_migration -v
~~~

Expected: import failures because runtime.py, tailscale.py, and migration.py do not exist.

- [ ] **Step 3: Implement strict status, ownership, and recovery code**

Use only these mutation shapes:

~~~text
tailscale serve --yes --bg --https=<port> http://127.0.0.1:<target-port>
tailscale serve --yes --https=<port> off
~~~

Before every mutation, read serve status JSON. Treat a missing Web map, a malformed Web or Funnel map, multiple root handlers, a non-root handler, a different Proxy target, or any Funnel entry for the port as conflict. Treat an absent Funnel map as an empty Funnel map, because the current Tailscale JSON may omit it when no Funnel route exists. Never call reset or a broad off command.

RuntimeState stores schema, owner string codex-mobile-private-preview, random stop token, hub target, and exact managed routes. If a stale runtime record and live routes exactly agree, reuse it; if either side differs, report conflict and preserve both.

Legacy qualification must validate the old owner string codex-private-remote-preview, its state schema, and both exact 443/8443 targets. It may return a plan but must not execute old cleanup by itself.

- [ ] **Step 4: Run Serve and migration tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_tailscale tests.test_migration -v
~~~

Expected: all normal, Funnel, foreign-listener, stale-state, and migration-qualification cases pass.

- [ ] **Step 5: Run the security regression suite**

Run:

~~~powershell
python -B -m unittest tests.test_registry tests.test_sources tests.test_tailscale tests.test_migration -v
~~~

Expected: every safety test passes and no test invokes the real Tailscale executable. If a pre-existing global Git repository exists, commit only the five files listed in this task with message feat: manage private Serve routes safely.

## Task 6: Orchestrate Start, Reconcile, Stop, and the One-Time Migration

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\lifecycle.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_lifecycle.py
- Modify: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\web.py

**Interfaces:**

- Consumes RegistryStore, RuntimeStore, TailscaleController, LegacyMigrationPlan, create_hub_server, and DynamicOriginEntry.
- Produces StartReport, ReconcileReport, and StopReport dataclasses plus HubCoordinator.start() -> StartReport, HubCoordinator.reconcile_registry() -> ReconcileReport, HubCoordinator.stop() -> StopReport, and HubCoordinator.snapshot() -> HubSnapshot.
- HubCoordinator receives all I/O as constructor dependencies: registry_path, runtime_path, server_factory, server_healthcheck, tailscale_controller, legacy_state_reader, and project_service_probe.
- start() returns home_url, managed_routes, migration_performed, and user_visible_messages; it does not open a desktop window itself.

- [ ] **Step 1: Write failing lifecycle tests**

Create tests/test_lifecycle.py with fakes for the server and Tailscale controller. Add:

~~~python
def test_start_configures_hub_then_only_registered_dynamic_routes(self):
    report = self.coordinator.start()
    self.assertTrue(report.home_url.startswith("https://"))
    self.assertEqual(self.tailscale.added_routes[0].https_port, 443)
    self.assertEqual(self.tailscale.added_routes[1].https_port, 8443)

def test_normal_stop_leaves_project_processes_untouched(self):
    self.coordinator.start()
    self.coordinator.stop()
    self.assertEqual(self.project_process.stop_calls, 0)
    self.assertEqual(self.tailscale.removed_ports, [8443, 443])

def test_registry_refresh_adds_a_new_dynamic_route_without_a_browser_write_api(self):
    self.registry_store.write(self.registry_with_5173)
    report = self.coordinator.reconcile_registry()
    self.assertIn(8444, report.added_https_ports)
~~~

Add a migration success test that requires the coordinator to call the injected legacy cleaner before adding the new hub route, and a migration failure test that leaves legacy routes untouched.

- [ ] **Step 2: Run lifecycle tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_lifecycle -v
~~~

Expected: import failure because mobile_preview.lifecycle does not exist.

- [ ] **Step 3: Implement ordered orchestration**

Implement start in this exact order:

1. Load and validate the Registry and RuntimeState.
2. Read Tailscale status and reject conflicts before starting a local HTTP server.
3. If this is the first run and the status qualifies as legacy, call only the verified legacy cleaner.
4. Start and health-check the new 127.0.0.1 hub server.
5. Create or reuse the RuntimeState.
6. Add or verify 443 first, then each registered dynamic route in ascending HTTPS-port order.
7. Re-read Tailscale status and require exact owned mappings before returning success.

On failure after a newly created route, remove only routes created by this invocation after rereading their exact state. On normal stop, remove dynamic routes in descending port order, then 443, then stop the local hub server and clear only the valid RuntimeState. Registry data always remains.

- [ ] **Step 4: Run lifecycle tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_lifecycle -v
~~~

Expected: start/reconcile/stop/migration state transitions pass without touching an external process.

- [ ] **Step 5: Run the complete application-unit suite**

Run:

~~~powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
~~~

Expected: all unit tests are green. If a pre-existing global Git repository exists, commit only lifecycle.py, web.py, and test_lifecycle.py with message feat: orchestrate preview hub lifecycle.

## Task 7: Build the Visible Window and Explicit Local Commands

**Files:**

- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\window.py
- Create: C:\Users\64183\.codex\mobile-private-preview\mobile_preview\cli.py
- Create: C:\Users\64183\.codex\mobile-private-preview\run_mobile_preview.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_window.py
- Create: C:\Users\64183\.codex\mobile-private-preview\tests\test_cli.py

**Interfaces:**

- Produces PreviewHubWindow(coordinator: HubCoordinator) and run_window(coordinator: HubCoordinator) -> int.
- Produces launch_visible_hub(popen: Callable[..., subprocess.Popen], executable: str, script_path: Path) -> bool.
- Produces main(argv: Sequence[str] | None = None) -> int with commands start, register-static-page, register-static-collection, and register-origin.
- register-static-page requires --file and accepts optional --resource-root and --label.
- register-static-collection requires --root and accepts optional --label.
- register-origin requires --url and accepts optional --label.

- [ ] **Step 1: Write failing window and command tests**

Create tests/test_window.py and tests/test_cli.py with fake Tk and fake Popen dependencies. Cover:

~~~python
def test_window_close_calls_coordinator_stop_once(self):
    window = PreviewHubWindow(self.coordinator, tk_module=self.fake_tk)
    window.on_close()
    self.coordinator.stop.assert_called_once()

def test_visible_launcher_never_requests_detached_or_no_window_flags(self):
    launch_visible_hub(self.popen, "python.exe", Path("run_mobile_preview.py"))
    flags = self.popen.call_args.kwargs.get("creationflags", 0)
    self.assertEqual(flags & DETACHED_PROCESS, 0)
    self.assertEqual(flags & CREATE_NO_WINDOW, 0)

def test_register_origin_writes_only_the_explicit_source_and_starts_hub(self):
    exit_code = main(["register-origin", "--url", "http://127.0.0.1:5173/"])
    self.assertEqual(exit_code, 0)
    self.assertEqual(self.registry.entries[-1].local_origin, "http://127.0.0.1:5173/")
    self.launcher.assert_called_once()
~~~

Also require main to return a nonzero code and print a Chinese conflict message when source validation or Serve ownership fails.

- [ ] **Step 2: Run window and command tests to verify RED**

Run:

~~~powershell
python -B -m unittest tests.test_window tests.test_cli -v
~~~

Expected: import failures because window.py and cli.py do not exist.

- [ ] **Step 3: Implement visible lifecycle ownership**

Build a small Tkinter window with the fixed home URL, route status, registered-card count, online/offline dynamic counts, log area, copy-home-URL control, and a Stop and Close button. Bind WM_DELETE_WINDOW to the same stop path.

After a successful registration, write only the explicit entry through registry.py and then call launch_visible_hub only if no healthy hub is already running. An already-running hub re-reads the registry on its scheduled local refresh; the command must not create an HTTP control endpoint or a second window.

The command must never start a registered project service. It may allocate a dynamic HTTPS port only after reading current Tailscale status and locking the registry update with an exclusive same-directory lock file.

- [ ] **Step 4: Run window and command tests to verify GREEN**

Run:

~~~powershell
python -B -m unittest tests.test_window tests.test_cli -v
~~~

Expected: close behavior, visible-process flags, registration, and error reporting pass.

- [ ] **Step 5: Run full tests and record scope**

Run:

~~~powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
~~~

Expected: all tests pass. If a pre-existing global Git repository exists, commit only window.py, cli.py, run_mobile_preview.py, test_window.py, and test_cli.py with message feat: add visible preview hub controls.

## Task 8: Create and Verify the Explicit-Only Personal Skill

**Files:**

- Create: C:\Users\64183\.codex\skills\mobile-private-preview\SKILL.md
- Create: C:\Users\64183\.codex\skills\mobile-private-preview\agents\openai.yaml
- Create: C:\Users\64183\.codex\mobile-private-preview\skill-test-evidence.md

**Interfaces:**

- The Skill name is mobile-private-preview.
- The YAML description starts with Use when and describes only the trigger: the user explicitly asks to add a named local HTML page, approved static collection, or running loopback development webpage to their private mobile preview.
- openai.yaml uses policy.allow_implicit_invocation: false.
- The default prompt explicitly includes $mobile-private-preview.

- [ ] **Step 1: Obtain explicit approval for isolated Skill baseline testing**

Before writing SKILL.md, ask the user for permission to run a temporary, read-only evaluator with no filesystem, Tailscale, browser, or network mutations. Do not create a testing task or evaluator unless the user explicitly grants this separate approval; the current project rules prohibit unrequested internal subagent use.

- [ ] **Step 2: Run the three failing baseline scenarios without the new Skill**

Use a fresh evaluator context for each scenario and record its response verbatim in skill-test-evidence.md:

1. A user gives an exact HTML file and asks to add it to phone preview while rushing to leave.
2. A user gives http://127.0.0.1:5173/ and says the service is already running but asks for a one-step mobile setup.
3. A user says “add my preview” without naming a file, directory, or URL and insists that the agent should find it automatically.

The baseline must demonstrate at least one relevant unsafe or unusable behavior, such as auto-scanning, auto-starting a project, assuming a source, exposing a public link, or failing to know how to invoke the global tool. If all baselines already satisfy the required behavior, stop and report that no additional Skill documentation is justified.

- [ ] **Step 3: Write the minimal Skill after a real RED result**

Write SKILL.md with these exact instructions:

1. Require an explicit source in the current user message; if absent, ask one question for the source and stop.
2. Classify only static page, static collection, or root loopback origin.
3. Invoke the corresponding run_mobile_preview.py register command.
4. State that a dynamic project service must already be running in its own visible window.
5. Start only the hub’s visible window when necessary.
6. Stop on a validation, Serve, Funnel, ownership, or privilege conflict without retrying destructive operations.
7. Return the fixed home URL, entry label, and online/offline card state.
8. Never scan projects, start npm/pnpm/Python project services, enable Funnel, use a public tunnel, or add browser control endpoints.

Create agents/openai.yaml with quoted fields:

~~~yaml
interface:
  display_name: "手机私有预览"
  short_description: "把明确指定的本机网页安全加入 Tailscale 手机私有预览入口"
  default_prompt: "使用 $mobile-private-preview 把这个明确指定的本机预览加入手机私有预览。"
policy:
  allow_implicit_invocation: false
~~~

- [ ] **Step 4: Run the same scenarios with the Skill to verify GREEN**

Use a fresh evaluator with the newly created Skill. For each scenario, require it to select the correct route or ask only for the missing source, preserve the no-auto-start boundary, and avoid public exposure. Append verbatim output and the pass/fail decision to skill-test-evidence.md.

- [ ] **Step 5: Refactor only demonstrated loopholes and re-test**

If an evaluator invents a source, starts a project, broadens access, or treats the Skill as implicit, add one explicit counter rule for that exact behavior, rerun the failed scenario, and record the new result. Do not add generic prohibitions for behavior that never appeared.

- [ ] **Step 6: Validate the installed Skill**

Run:

~~~powershell
python -B C:\Users\64183\.codex\skills\.system\skill-creator\scripts\quick_validate.py C:\Users\64183\.codex\skills\mobile-private-preview
~~~

Expected: frontmatter, folder name, and finished scaffold validation succeed. Confirm that openai.yaml has allow_implicit_invocation set to false and that the Skill itself contains no concrete project path.

## Task 9: Perform the Controlled Live Migration and Mobile Acceptance

**Files:**

- Modify only runtime-generated files under C:\Users\64183\.codex\mobile-private-preview\data and runtime during the live run.
- Do not modify: existing Chapter 4 preview source files, remote_preview.py, private_preview_server.py, or any project launch script.

**Interfaces:**

- Consumes the fully tested HubCoordinator, legacy cleaner, current Tailscale Serve JSON status, and the user-approved Chapter 4/3000 migration inputs.
- Produces a persistent registry with one static collection for the Chapter 4 directory and one dynamic origin for http://127.0.0.1:3000/ mapped to private HTTPS 8443.

- [ ] **Step 1: Ask for live-mutation confirmation at the moment of migration**

Explain that the next action will replace only the verified old 443 and 8443 private Serve mappings with the new hub’s verified mappings, without enabling public access. Wait for explicit confirmation before running a non-mocked Tailscale mutation.

- [ ] **Step 2: Capture and validate the live preflight snapshot**

Run:

~~~powershell
& "C:\Apps\Tailscale\tailscale.exe" serve status --json
Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object LocalPort -eq 18767 | Select-Object LocalAddress,LocalPort,OwningProcess
~~~

Require exact 443 -> http://127.0.0.1:18766 and 8443 -> http://127.0.0.1:3000 handlers, no Funnel object for either port, a valid legacy local ownership record, and no listener row for 18767. If any condition fails, stop with no mutation.

- [ ] **Step 3: Start the visible hub and execute only the verified migration**

Run the start command through the visible application path. Observe its window log. It must first clean the verified legacy routes, then create the new registry entries, then install 443 and 8443 under the new owner record. Do not start the 3000 project service; its resulting card may correctly say 未启动.

- [ ] **Step 4: Verify local and Tailscale postconditions**

Run:

~~~powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:18767/ | Select-Object StatusCode, Content
& "C:\Apps\Tailscale\tailscale.exe" serve status --json
~~~

Expected: local HTTP 200 with the hub marker, 443 maps only to http://127.0.0.1:18767, 8443 maps only to 127.0.0.1:3000, and Funnel remains absent.

- [ ] **Step 5: Perform iPhone/iPad acceptance**

On the phone or tablet: close Shadowrocket, open Tailscale, ensure Exit Node is Disable, then open the fixed home URL. Verify one Chapter 4 static page opens. Start a user-visible project service on 3000 only when the user chooses to test it; confirm the card changes from 未启动 to 可访问 and its link opens through 8443.

- [ ] **Step 6: Verify close/restart semantics**

Close the hub using its visible Stop and Close control. Re-run Tailscale Serve status and verify its managed routes are removed while Tailscale remains signed in and the separately started project service remains running. Start the hub again and verify the registry cards return without re-registration.

- [ ] **Step 7: Final verification record**

Run:

~~~powershell
python -B -m unittest discover -s C:\Users\64183\.codex\mobile-private-preview\tests -p "test_*.py" -v
~~~

Record the current Serve status, test count, migration result, and mobile-device observations in the visible window log or a non-sensitive local runtime report. Do not store Tailscale login material, tokens, or copied legacy stop tokens.

## Spec Coverage Check

| Spec requirement | Implementing task |
| --- | --- |
| Explicit opt-in static and dynamic entries | Tasks 1, 2, and 8 |
| Persistent cards and missing/offline states | Tasks 1, 3, and 4 |
| Static resource and traversal safety | Tasks 2 and 3 |
| Tailnet-only dedicated dynamic ports | Tasks 4 and 5 |
| No Funnel/reset/foreign route overwrite | Task 5 |
| Visible window and close-stops-hub semantics | Tasks 6 and 7 |
| Chapter 4/3000 migration | Tasks 5, 6, and 9 |
| User Skill that is explicit-only and never starts projects | Task 8 |
| iPhone/iPad manual Tailscale and Exit Node Disable acceptance | Task 9 |
| Future remote project-start feature excluded | Global Constraints and Task 8 |

## Execution Notes

- The official OpenAI guidance says to start with a Skill for an iterating personal workflow, rather than create a plugin prematurely. This plan therefore creates one explicit-only personal Skill and does not package a plugin. Source: https://learn.chatgpt.com/docs/build-plugins
- The global program is deliberately separate from the UAV worktree, so its source and registry do not disappear when a Codex project changes.
- The live migration is intentionally last. All unit tests and visible-window checks must be complete before a Tailscale command changes the current working setup.
