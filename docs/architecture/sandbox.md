# Sandbox Execution

## Threat model

The Worker process runs trusted platform code. The sandbox exists for code
the platform does not trust: model-generated Python today, third-party MCP
servers or shell tools tomorrow. Assume that code is fully attacker
controlled (prompt injection, malicious Skill input) and may try to:

- read host files: credentials, `.env`, database configuration, other
  tenants' or tasks' files;
- exfiltrate data over the network or reach internal services;
- exhaust CPU, memory, disk, processes or output bandwidth;
- persist beyond the task or affect later tasks;
- escape the sandbox and compromise the host or other tenants.

AgentHub is multi-tenant, and tenant code is untrusted by definition.
That rules out namespace-only isolation (bubblewrap, plain Docker): every
tenant's syscalls still enter the shared host kernel, so one kernel
vulnerability escapes all tenants at once. Instance isolation solves
"tenants cannot see each other"; multi-tenant hostile code also needs
"tenants cannot escape", which means kernel isolation.

## Isolation boundary

Execution uses gVisor (`runsc`): tenant syscalls are served by gVisor's
user-space kernel (the Sentry) and never reach the host kernel directly.
Each execution is a fresh ephemeral OCI container:

- only the current task workspace is bound writable, at `/workspace`;
- `/usr`, `/usr/local`, `/lib`, `/lib64` are read-only; host home,
  credentials and configuration are not mounted at all (`/etc/passwd`
  does not exist inside);
- environment is an explicit allow-list (`PATH`, `HOME=/workspace`,
  `LANG`, `PYTHONDONTWRITEBYTECODE`), never inherited;
- `--network=none` plus a private network namespace: no network at all;
- all capabilities dropped, `noNewPrivileges`, masked `/proc` paths;
- rlimits cap CPU seconds, file size, process count, open files and core
  dumps; OCI memory and pids limits cap the container;
- a wall-clock timeout kills the whole process group;
- stdout/stderr are drained with a hard byte cap and truncation is
  reported, so output cannot exhaust Worker memory.

Reading code and producing a diff needs no sandbox; only execution does.
Accordingly `code.execute_python` is WRITE permission, non-idempotent,
dispatched only through the Connector Router + Tool Execution Ledger, and
absent from read-only Skill allow-lists unless a deployment sets
`AGENT_ALLOW_CODE_EXECUTION=true`. Artifacts written to `/workspace` are
visible to later steps of the same attempt and removed with the workspace.

## Fail-closed

If runsc is unavailable and the sandbox is enabled (the default),
execution is refused with `SANDBOX_UNAVAILABLE`. It never degrades to
namespace isolation or to running code bare in the Worker process:
silently weakening isolation is worse than refusing. `SANDBOX_ENABLED=false`
is an explicit local-development escape hatch and logs a warning on every
run. Local development on macOS cannot run gVisor; use the escape hatch
locally and let CI (Linux, runsc installed) run the sandbox tests.

## Workspace isolation vs sandbox

Per-task workspaces (see `worker-process.md`) are filesystem hygiene for
trusted handler code: task B cannot see task A's files. The sandbox is the
security boundary for untrusted code: even code actively trying to escape
cannot reach the host kernel. They compose: the sandbox binds exactly one
task workspace, so isolation between tasks and isolation from the host hold
at the same time.

## Deployment

The image installs a pinned `runsc` release. On a bare Linux host nothing
else is needed. Nested inside a container (Docker Compose), gVisor's
systrap platform needs `ptrace`, so Compose ships `seccomp=unconfined` as
the pragmatic fallback with the trade-off noted, plus
`SANDBOX_IGNORE_CGROUPS=true` because the nested container has no cgroup
delegation (OCI rlimits still apply). In production prefer a tailored
seccomp profile allowing `ptrace`/`clone`, a dedicated sandbox node pool
with no cloud credentials and the metadata endpoint blocked, and per-tenant
quotas at admission. Do not run the Worker `privileged: true`: that
defeats the boundary the sandbox exists to provide.

## Residual risk

gVisor shrinks the host-kernel attack surface but is not a virtual
machine: Sentry vulnerabilities, side channels and resource abuse within
the configured limits remain possible, and syscall-heavy workloads pay a
performance tax. Stronger requirements (hostile code at large scale) call
for microVM isolation (Firecracker) behind the same `SandboxExecutor`
interface, plus egress policy if network access is ever granted to
sandboxed tools.
