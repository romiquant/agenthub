"""Sandboxed execution of untrusted code via bubblewrap namespaces.

The Worker process itself runs trusted code; the sandbox exists for code
the platform does not trust (model-generated Python, third-party tools).
Isolation boundary, enforced by bubblewrap user/mount/network namespaces:

- only the current task workspace is writable, bound at /workspace;
- system directories (/usr, /lib, /lib64) are read-only;
- the host home, credentials and database configuration are not mounted;
- the environment is cleared, then a small allow-list is injected;
- no network (--unshare-all), no host process visibility;
- CPU/memory/file-size/process-count rlimits, wall-clock timeout that
  kills the whole process group, capped stdout/stderr.

Fail-closed: when bubblewrap is unavailable and the sandbox is enabled,
execution is refused. It never silently degrades to running bare. The
only way to run without isolation is the explicit development switch
``sandbox_enabled=False``.

This is namespace isolation, not a virtual machine: it shares the host
kernel, so kernel vulnerabilities and side channels remain residual risk.
"""

import logging
import os
import resource
import selectors
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("agenthub.runtime.sandbox")

_MAX_CODE_BYTES = 64 * 1024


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
    def _set() -> None:
        resource.setrlimit(
            resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + 1)
        )
        memory = limits.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        file_size = limits.file_size_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_size, file_size))
        resource.setrlimit(
            resource.RLIMIT_NPROC, (limits.max_processes, limits.max_processes)
        )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    return _set


class BubblewrapSandboxExecutor:
    """Runs Python inside bubblewrap namespaces, or refuses to run."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        limits: SandboxLimits | None = None,
        bwrap_path: str = "bwrap",
        python_path: str = "/usr/bin/python3",
    ):
        self._enabled = enabled
        self._limits = limits or SandboxLimits()
        self._bwrap_path = bwrap_path
        self._python_path = python_path

    @property
    def available(self) -> bool:
        return shutil.which(self._bwrap_path) is not None

    def _command(self, workspace: Path) -> list[str]:
        if not self._enabled:
            # Explicit development-only escape hatch; never the default.
            logger.warning("sandbox disabled by configuration; running code bare")
            return [self._python_path, "-I", "-"]
        bwrap = shutil.which(self._bwrap_path)
        if bwrap is None:
            raise SandboxUnavailable(
                "bubblewrap is not available; refusing to execute untrusted "
                "code without isolation"
            )
        command = [
            bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", "/workspace",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "LANG", "C.UTF-8",
        ]
        for system_dir in ("/usr", "/lib", "/lib64"):
            if Path(system_dir).exists():
                command += ["--ro-bind", system_dir, system_dir]
        command += [
            "--bind", str(workspace), "/workspace",
            "--chdir", "/workspace",
            self._python_path, "-I", "-",
        ]
        return command

    def execute_python(self, code: str, workspace: Path) -> SandboxResult:
        if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            raise ValueError("code exceeds the sandbox size limit")
        workspace = Path(workspace)
        if not workspace.is_dir():
            raise SandboxUnavailable("task workspace does not exist")
        command = self._command(workspace)
        started = time.monotonic()
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(workspace) if not self._enabled else None,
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
