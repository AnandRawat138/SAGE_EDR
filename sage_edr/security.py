"""Safety boundary for SAGE-EDR simulators.

Every file a simulator touches must resolve INSIDE the allowlisted sandbox directory; every registry
write must be under the dedicated lab key. Active simulation is opt-in (SAGE_EDR_ENABLE_ACTIVE=1).
These checks run before any side effect, mirroring the network allowlist in SAGE-IDS.
"""
from __future__ import annotations

import os
from pathlib import Path

# A dedicated, removable HKCU subkey. Nothing outside it is ever written.
LAB_REG_SUBKEY = r"Software\SAGE_EDR_LAB"


class ActiveSimDisabled(RuntimeError):
    """Raised when a simulator runs without the opt-in flag set."""


class PathNotInSandbox(PermissionError):
    """Raised when a simulated action targets a path outside the sandbox."""


class Sandbox:
    def __init__(self, root: Path, active_enabled: bool):
        self.root = Path(root).resolve()
        self.active_enabled = active_enabled
        self.root.mkdir(parents=True, exist_ok=True)

    def require_active(self) -> None:
        if not self.active_enabled:
            raise ActiveSimDisabled(
                "active simulation disabled (opt-in: set SAGE_EDR_ENABLE_ACTIVE=1)")

    def resolve(self, relpath: str | os.PathLike) -> Path:
        """Resolve a path and guarantee it stays within the sandbox root."""
        p = (self.root / relpath).resolve() if not os.path.isabs(relpath) else Path(relpath).resolve()
        try:
            p.relative_to(self.root)
        except ValueError as e:
            raise PathNotInSandbox(f"path {p} is outside sandbox {self.root}") from e
        return p

    def check(self, p: Path) -> Path:
        """Validate an already-constructed absolute path is inside the sandbox."""
        p = Path(p).resolve()
        try:
            p.relative_to(self.root)
        except ValueError as e:
            raise PathNotInSandbox(f"path {p} is outside sandbox {self.root}") from e
        return p

    def clean(self) -> None:
        """Remove sandbox contents between trials (keeps the root)."""
        import shutil
        for child in self.root.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
