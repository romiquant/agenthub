"""Sandboxed execution of untrusted code via gVisor (runsc).

The Worker process itself runs trusted code; the sandbox exists for code
the platform does not trust (model-generated Python, third-party tools).
AgentHub is multi-tenant, so the isolation boundary must not share the
host kernel with tenant code: namespace isolation (bubblewrap/Docker)
still routes every syscall into the host kernel, where one kernel
vulnerability escapes every tenant at once. gVisor interposes a
user-space kernel (the Sentry) between tenant code and the host, so
tenant syscalls never reach the host kernel directly.

Each execution is a fresh, ephemeral OCI container run by ``runsc``:

- only the current task workspace is writable, bound at /workspace;
- system directories (/usr, /usr/local, /lib, /lib64) are read-only;
- the host home, credentials and database configuration are not mounted;
- the environment is an explicit allow-list, never inherited;
- no network (--network=none plus a private network namespace);
- all capabilities dropped, noNewPrivileges, masked /proc paths;
- CPU/memory/file-size/process-count rlimits, memory and pids cgroup
  limits, wall-clock timeout that kills the whole process group,
  capped stdout/stderr.

Fail-closed: when runsc is unavailable and the sandbox is enabled,
execution is refused. It never silently degrades to namespace isolation
or to running bare. The only way to run without isolation is the
explicit development switch ``sandbox_enabled=False``.
"""

import json
import logging
import os
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("agenthub.runtime.sandbox")

_MAX_CODE_BYTES = 64 * 1024
_SYSTEM_DIRS = ("/usr", "/usr/local", "/lib", "/lib64")


class SandboxUnavailable(Exception):
    """Raised when sandboxed execution cannot be provided (fail-closed)."""


@dataclass(frozen=True)
class SandboxLimits:
    timeout_seconds: float = 10.0
    cpu_seconds: int = 5
    memory_mb: int = 512
    file_size_mb: int = 16
    max_processes: int = 64
    output_bytes: int = 64 * 1024


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    output_truncated: bool
    duration_ms: int

    def to_dict(self) -> dict:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "output_truncated": self.output_truncated,
            "duration_ms": self.duration_ms,
        }


class SandboxExecutor(Protocol):
    def execute_python(self, code: str, workspace: Path) -> SandboxResult: ...


def _apply_rlimits(limits: SandboxLimits):
    """Host-side rlimits for the runsc process itself (defense in depth).

    The tenant process gets its own rlimits from the OCI spec; these cap
    the Sentry/gofer processes the Worker spawns on the host.
    """

    def _set() -> None:
        resource.setrlimit(
            resource.RLIMIT_CPU, (limits.cpu_seconds + 5, limits.cpu_seconds + 10)
        )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))

    return _set


class GVisorSandboxExecutor:
    """Runs Python inside a gVisor sandbox, or refuses to run."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        limits: SandboxLimits | None = None,
        runsc_path: str = "runsc",
        python_path: str | None = None,
        ignore_cgroups: bool = False,
    ):
        self._enabled = enabled
        self._limits = limits or SandboxLimits()
        self._runsc_path = runsc_path
        # The interpreter must exist inside the sandbox rootfs, which
        # bind-mounts the host system dirs read-only, so default to the
        # Worker's own interpreter path.
        # Resolve symlinks (venvs) so the path exists under the read-only
        # system bind mounts inside the sandbox.
        self._python_path = python_path or str(Path(sys.executable).resolve())
        # Nested deployments (Worker itself in a container without cgroup
        # delegation) cannot create cgroups; rlimits and the OCI memory /
        # pids limits still apply where the runtime supports them.
        self._ignore_cgroups = ignore_cgroups

    @property
    def available(self) -> bool:
        return shutil.which(self._runsc_path) is not None

    def _oci_spec(self, workspace: Path) -> dict:
        limits = self._limits
        mounts = [
            {
                "destination": system_dir,
                "type": "bind",
                "source": system_dir,
                "options": ["rbind", "ro"],
            }
            for system_dir in _SYSTEM_DIRS
            if Path(system_dir).exists()
        ]
        mounts += [
            {
                "destination": "/workspace",
                "type": "bind",
                "source": str(workspace),
                "options": ["rbind", "rw"],
            },
            {"destination": "/proc", "type": "proc", "source": "proc"},
            {
                "destination": "/tmp",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": ["nosuid", "nodev", "size=67108864"],
            },
            {
                "destination": "/dev",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": ["nosuid", "size=65536k", "mode=755"],
            },
        ]
        return {
            "ociVersion": "1.0.2",
            "process": {
                "terminal": False,
                # Same uid/gid as the Worker so the workspace bind is
                # writable; inside gVisor this uid has no host meaning
                # beyond the gofer's file access checks.
                "user": {"uid": os.getuid(), "gid": os.getgid()},
                "args": [self._python_path, "-I", "-"],
                "env": [
                    "PATH=/usr/local/bin:/usr/bin:/bin",
                    "HOME=/workspace",
                    "PYTHONDONTWRITEBYTECODE=1",
                    "LANG=C.UTF-8",
                ],
                "cwd": "/workspace",
                "capabilities": {
                    "bounding": [],
                    "effective": [],
                    "inheritable": [],
                    "permitted": [],
                    "ambient": [],
                },
                "rlimits": [
                    {"type": "RLIMIT_NOFILE", "hard": 256, "soft": 256},
                    {
                        "type": "RLIMIT_NPROC",
                        "hard": limits.max_processes,
                        "soft": limits.max_processes,
                    },
                    {
                        "type": "RLIMIT_FSIZE",
                        "hard": limits.file_size_mb * 1024 * 1024,
                        "soft": limits.file_size_mb * 1024 * 1024,
                    },
                    {
                        "type": "RLIMIT_CPU",
                        "hard": limits.cpu_seconds + 1,
                        "soft": limits.cpu_seconds,
                    },
                    {"type": "RLIMIT_CORE", "hard": 0, "soft": 0},
                ],
                "noNewPrivileges": True,
            },
            "root": {"path": "rootfs", "readonly": True},
            "mounts": mounts,
            "linux": {
                "namespaces": [
                    {"type": "pid"},
                    {"type": "network"},
                    {"type": "ipc"},
                    {"type": "uts"},
                    {"type": "mount"},
                ],
                "resources": {
                    "memory": {"limit": limits.memory_mb * 1024 * 1024},
                    "pids": {"limit": limits.max_processes},
                },
                "maskedPaths": [
                    "/proc/kcore",
                    "/proc/keys",
                    "/proc/latency_stats",
                    "/proc/timer_list",
                    "/proc/sched_debug",
                ],
                "readonlyPaths": [
                    "/proc/asound",
                    "/proc/bus",
                    "/proc/fs",
                    "/proc/irq",
                    "/proc/sys",
                    "/proc/sysrq-trigger",
                ],
            },
        }

    def execute_python(self, code: str, workspace: Path) -> SandboxResult:
        if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            raise ValueError("code exceeds the sandbox size limit")
        workspace = Path(workspace).resolve()
        if not workspace.is_dir():
            raise SandboxUnavailable("task workspace does not exist")
        if not self._enabled:
            # Explicit development-only escape hatch; never the default.
            logger.warning("sandbox disabled by configuration; running code bare")
            return self._run(
                [self._python_path, "-I", "-"], code, cwd=str(workspace)
            )
        runsc = shutil.which(self._runsc_path)
        if runsc is None:
            raise SandboxUnavailable(
                "gVisor (runsc) is not available; refusing to execute "
                "untrusted code without kernel isolation"
            )
        container_id = f"agenthub-{uuid.uuid4().hex[:16]}"
        with tempfile.TemporaryDirectory(prefix="agenthub-sandbox-") as tmp:
            bundle = Path(tmp) / "bundle"
            (bundle / "rootfs").mkdir(parents=True)
            (bundle / "config.json").write_text(
                json.dumps(self._oci_spec(workspace)), encoding="utf-8"
            )
            state_root = Path(tmp) / "state"
            command = [runsc, "--network=none", f"--root={state_root}"]
            if self._ignore_cgroups:
                command.append("--ignore-cgroups")
            command += ["run", "--bundle", str(bundle), container_id]
            try:
                return self._run(command, code, cwd=None)
            finally:
                # Best-effort cleanup of any container state runsc kept.
                subprocess.run(
                    [runsc, f"--root={state_root}", "delete", "--force", container_id],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )

    def _run(self, command: list[str], code: str, cwd: str | None) -> SandboxResult:
        started = time.monotonic()
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env={},
            start_new_session=True,
            preexec_fn=_apply_rlimits(self._limits),
        )
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None
        try:
            process.stdin.write(code.encode("utf-8"))
            process.stdin.close()
        except BrokenPipeError:
            pass
        stdout, stderr, truncated, timed_out = self._collect(process, started)
        return SandboxResult(
            exit_code=None if timed_out else process.returncode,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            output_truncated=truncated,
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    def _collect(
        self, process: subprocess.Popen, started: float
    ) -> tuple[bytes, bytes, bool, bool]:
        """Read capped output until exit or wall-clock timeout.

        Output beyond the cap is drained and discarded so a chatty program
        cannot exhaust Worker memory; the truncation is reported.
        """
        cap = self._limits.output_bytes
        buffers: dict[int, bytearray] = {
            process.stdout.fileno(): bytearray(),  # type: ignore[union-attr]
            process.stderr.fileno(): bytearray(),  # type: ignore[union-attr]
        }
        truncated = False
        selector = selectors.DefaultSelector()
        for stream in (process.stdout, process.stderr):
            os.set_blocking(stream.fileno(), False)  # type: ignore[union-attr]
            selector.register(stream, selectors.EVENT_READ)
        deadline = started + self._limits.timeout_seconds
        timed_out = False
        try:
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                for key, _ in selector.select(timeout=min(remaining, 0.1)):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    buffer = buffers[key.fd]
                    room = cap - len(buffer)
                    if room > 0:
                        buffer += chunk[:room]
                    if len(chunk) > room:
                        truncated = True
                if process.poll() is not None and not selector.get_map():
                    break
        finally:
            selector.close()
        if timed_out:
            self._kill_group(process)
        process.wait()
        # Drain anything left after exit without blocking.
        for stream, buffer in (
            (process.stdout, buffers[process.stdout.fileno()]),  # type: ignore[union-attr]
            (process.stderr, buffers[process.stderr.fileno()]),  # type: ignore[union-attr]
        ):
            try:
                while True:
                    chunk = os.read(stream.fileno(), 65536)  # type: ignore[union-attr]
                    if not chunk:
                        break
                    room = cap - len(buffer)
                    if room > 0:
                        buffer += chunk[:room]
                    if len(chunk) > room:
                        truncated = True
            except (BlockingIOError, OSError):
                pass
        return (
            bytes(buffers[process.stdout.fileno()]),  # type: ignore[union-attr]
            bytes(buffers[process.stderr.fileno()]),  # type: ignore[union-attr]
            truncated,
            timed_out,
        )

    @staticmethod
    def _kill_group(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                pass
