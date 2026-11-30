from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PyQt6 import QtCore

logger = logging.getLogger(__name__)


class WorkerThread(QtCore.QThread):
    finished_with_result = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int, str)

    def __init__(self, task: Callable[[], Any], parent=None):
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result = self._task()
            if not self.isInterruptionRequested():
                self.finished_with_result.emit(result)
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            logger.exception("Background worker task failed")
            self.failed.emit(str(exc))

    def report_progress(self, value: int, message: str = "") -> None:
        """Thread-safe callback for tasks that can expose coarse real progress."""
        self.check_cancelled()
        self.progress.emit(max(0, min(100, int(value))), str(message))

    def check_cancelled(self) -> None:
        """Allow long computations to stop between units of work without emitting progress."""
        if self.isInterruptionRequested():
            raise InterruptedError("Background task cancellation requested")

    def cancel(self) -> None:
        """Request cooperative cancellation without destroying a running QThread."""
        self.requestInterruption()
        self.quit()
