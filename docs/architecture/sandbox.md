# Sandbox Execution

## Threat model

The Worker process runs trusted platform code. The sandbox exists for code
the platform does not trust: model-generated Python today, third-party MCP
servers or shell tools tomorrow. Assume that code is fully attacker
controlled (prompt injection, malicious Skill input) and may try to:

- read host files: credentials, `.env`, database configuration, other
  tasks' files;
- exfiltrate data over the network or reach internal services;
- exhaust CPU, memory, disk, processes or output bandwidth;
- persist beyond the task or affect later tasks.

## Isolation boundary

Execution uses bubblewrap (`bwrap`) user/mount/network namespaces:

- only the current task workspace is bound writable, at `/workspace`;
- `/usr`, `/lib`, `/lib64` are read-only; host home, credentials and
  configuration are not mounted at all (`/etc/passwd` does not exist
  inside);
- environment is cleared, then a small allow-list is injected
  (`PATH`, `HOME=/workspace`, `LANG`, `PYTHONDONTWRITEBYTECODE`);
- `--unshare-all` removes network, PID, IPC, UTS and cgroup visibility;
- rlimits cap CPU seconds, address space, file size, process count, open
  files and core dumps;
- a wall-clock timeout kills the whole process group;
- stdout/stderr are drained with a hard byte cap and truncation is
  reported, so output cannot exhaust Worker memory.

The tool is `code.execute_python`, WRITE permission, non-idempotent,
dispatched only through the Connector Router + Tool Execution Ledger, and
absent from read-only Skill allow-lists unless a deployment sets
`AGENT_ALLOW_CODE_EXECUTION=true`. Artifacts written to `/workspace` are
visible to later steps of the same attempt and removed with the workspace.

## Fail-closed

If bubblewrap is unavailable and the sandbox is enabled (the default),
execution is refused with `SANDBOX_UNAVAILABLE`. It never degrades to
running code bare in the Worker process. `SANDBOX_ENABLED=false` is an
explicit local-development escape hatch and logs a warning on every run.

## Workspace isolation vs sandbox

Per-task workspaces (see `worker-process.md`) are filesystem hygiene for
trusted handler code: task B cannot see task A's files. The sandbox is the
security boundary for untrusted code: even code actively trying to escape
cannot see the host. They compose: the sandbox binds exactly one task
workspace, so isolation between tasks and isolation from the host hold at
the same time.

## Deployment

The image installs `bubblewrap`. The Worker container needs unprivileged
user namespaces on the host (`kernel.unprivileged_userns_clone=1`) and a
seccomp profile permitting `clone`/`unshare`; Compose ships
`seccomp=unconfined` as the pragmatic fallback with the trade-off noted.
Do not run the Worker `privileged: true`: that defeats the boundary the
sandbox exists to provide.

## Residual risk

Namespace isolation shares the host kernel. It is not a virtual machine:
kernel vulnerabilities, side channels and resource abuse within the
configured limits remain possible. Stronger requirements (multi-tenant
hostile code at scale) call for microVM isolation (Firecracker/gVisor)
behind the same `SandboxExecutor` interface, plus egress policy if network
access is ever granted to sandboxed tools.
