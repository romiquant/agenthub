"""Per-task-attempt workspace isolation for Worker execution.

Each claimed task attempt gets its own directory under a configured root.
The directory is created before the handler runs and removed afterwards,
whatever the outcome, so files left behind by task A are never visible to
task B on the same Worker process.

This is filesystem hygiene for trusted handler code, not a sandbox: code
running in the Worker process can still bypass it. Untrusted code execution
needs a real sandbox (container/microVM) on top of this.

The workspace is ephemeral. A recovered attempt receives a fresh directory;
durable state lives in checkpoints, and artifacts that must survive must be
persisted to the database or object storage before the handler returns.
"""

import logging
import os
import secrets
import shutil
import tempfile
from pathlib import Path
from types import TracebackType
from uuid import UUID

logger = logging.getLogger("agenthub.runtime.workspace")

DEFAULT_WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "agenthub-workspaces"


class WorkspaceError(ValueError):
    """Raised when a path would escape the task workspace."""


class TaskWorkspace:
    """One task attempt's isolated directory."""

    def __init__(self, path: Path, task_id: UUID, attempt: int):
        self._path = path
        self.task_id = task_id
        self.attempt = attempt
        self._cleaned = False

    @property
    def path(self) -> Path:
        return self._path

    def __fspath__(self) -> str:
        return str(self._path)

    def resolve(self, relative_path: str | Path) -> Path:
        """Resolve a path inside the workspace, rejecting any escape.

        Absolute paths, ``..`` traversal and symlink escapes are refused.
        The returned path may not exist yet; its parent is guaranteed to be
        inside the workspace at resolution time.
        """
        candidate_input = Path(relative_path)
        if candidate_input.is_absolute():
            raise WorkspaceError("absolute paths are not allowed in a task workspace")
        if ".." in candidate_input.parts:
            raise WorkspaceError("path traversal is not allowed in a task workspace")
        root = self._path.resolve()
        candidate = (root / candidate_input).resolve()
        if candidate != root and root not in candidate.parents:
            raise WorkspaceError("path escapes the task workspace")
        return candidate

    def cleanup(self) -> bool:
        """Remove the workspace tree. Failures are logged, never raised."""
        if self._cleaned:
            return True
        self._cleaned = True
        try:
            if self._path.is_symlink() or self._path.is_file():
                self._path.unlink(missing_ok=True)
            elif self._path.exists():
                shutil.rmtree(self._path)
        except OSError:
            logger.warning(
                "failed to clean task workspace %s", self._path, exc_info=True
            )
            return False
        return True

    def __enter__(self) -> "TaskWorkspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.cleanup()


class WorkspaceManager:
    """Creates isolated per-attempt workspaces under one root directory."""

    def __init__(self, root: str | Path | None = None):
        self._root = Path(root) if root else DEFAULT_WORKSPACE_ROOT

    @property
    def root(self) -> Path:
        return self._root

    def create(self, task_id: UUID | str, attempt: int) -> TaskWorkspace:
        task_uuid = UUID(str(task_id))
        if not isinstance(attempt, int) or attempt < 1:
            raise WorkspaceError("attempt must be a positive integer")
        self._root.mkdir(parents=True, exist_ok=True, mode=0o700)
        _restrict_permissions(self._root)
        # The random suffix prevents collisions when two Workers briefly
        # execute the same task attempt (lease handover races).
        name = f"{task_uuid}-attempt-{attempt}-{secrets.token_hex(4)}"
        path = self._root / name
        path.mkdir(mode=0o700)
        _restrict_permissions(path)
        return TaskWorkspace(path, task_uuid, attempt)


def _restrict_permissions(path: Path) -> None:
    if os.name == "posix":
        try:
            path.chmod(0o700)
        except OSError:
            logger.warning("could not restrict workspace permissions on %s", path)
