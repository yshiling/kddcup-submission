from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any


def execute_python_code(context_root: Path, code: str, *, timeout_seconds: int = 30) -> dict[str, Any]:
    resolved_context_root = context_root.resolve()
    wrapped = textwrap.dedent(
        f"""
        from pathlib import Path
        context_root = r"{resolved_context_root.as_posix()}"
        Path = Path
        __name__ = "__main__"
        {code}
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", wrapped],
            cwd=resolved_context_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "success": False,
            "output": exc.stdout or "",
            "stderr": exc.stderr or "",
            "error": f"Python execution timed out after {timeout_seconds} seconds.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "output": "",
            "stderr": "",
            "error": str(exc),
        }

    return {
        "success": proc.returncode == 0,
        "output": proc.stdout,
        "stderr": proc.stderr,
        "error": "" if proc.returncode == 0 else (proc.stderr.strip() or f"Python exited with code {proc.returncode}."),
    }
