# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Bounded Undo / Redo stack for app state snapshots."""

from __future__ import annotations

import copy
from typing import Any


class UndoStack:
    def __init__(self, limit: int = 30):
        self.items: list[tuple[str, Any]] = []
        self.limit = limit

    def push(self, label: str, snap: Any) -> None:
        self.items.append((label, copy.deepcopy(snap)))
        if len(self.items) > self.limit:
            del self.items[: len(self.items) - self.limit]

    def pop(self) -> tuple[str, Any] | None:
        return self.items.pop() if self.items else None

    def labels(self) -> list[str]:
        return [lbl for lbl, _ in self.items]

    def clear(self) -> None:
        self.items.clear()
