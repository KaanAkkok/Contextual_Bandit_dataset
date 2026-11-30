"""Append-only JSONL trajectory writer and resume-capable reader."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class JsonlTrajectoryLogger:
    """Writes turns.jsonl, sessions.jsonl, and optional checkpoints in UTF-8."""

    def __init__(self, out_dir: str | Path) -> None:
        self._lock = threading.Lock()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.turns_path = self.out_dir / "turns.jsonl"
        self.sessions_path = self.out_dir / "sessions.jsonl"
        self.errors_path = self.out_dir / "errors.jsonl"
        self.bandit_path = self.out_dir / "bandit_state.json"
        self.manifest_path = self.out_dir / "manifest.json"

    def _append_line(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()

    def log_turn(self, record: dict[str, Any]) -> None:
        self._append_line(self.turns_path, record)

    def log_session(self, record: dict[str, Any]) -> None:
        self._append_line(self.sessions_path, record)

    def log_session_atomic(
        self,
        turn_records: list[dict[str, Any]],
        session_record: dict[str, Any],
    ) -> None:
        """Atomically append all turns of a completed session followed by its session summary."""
        turn_lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in turn_records]
        session_line = json.dumps(session_record, ensure_ascii=False) + "\n"
        with self._lock:
            if turn_lines:
                with self.turns_path.open("a", encoding="utf-8") as fh:
                    fh.writelines(turn_lines)
                    fh.flush()
            with self.sessions_path.open("a", encoding="utf-8") as fh:
                fh.write(session_line)
                fh.flush()

    def log_error(self, record: dict[str, Any]) -> None:
        self._append_line(self.errors_path, record)

    def completed_session_ids(self) -> set[str]:
        if not self.sessions_path.exists():
            return set()
        done: set[str] = set()
        for line in self.sessions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("session_id"):
                    done.add(str(rec["session_id"]))
            except json.JSONDecodeError:
                continue
        return done

    def save_bandit_state(self, payload: dict[str, Any]) -> None:
        self.bandit_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def save_manifest(self, payload: dict[str, Any]) -> None:
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
