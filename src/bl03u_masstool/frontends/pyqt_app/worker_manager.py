"""Manages background worker threads and their lifecycle.

Ensures only one worker runs at a time and handles proper
cleanup of threads to prevent resource leaks.
"""

from __future__ import annotations

from PyQt6.QtCore import QObject, QThread

from .worker import ProjectWorker


class WorkerManager(QObject):
    """Manages the lifecycle of background project workers.

    Ensures:
    - Only one worker runs at a time
    - Proper thread cleanup
    - Signal connections are properly established
    - Cancellation works correctly
    """

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.current_worker: ProjectWorker | None = None
        self.current_thread: QThread | None = None
        self._quit_connections = []

    def run_worker(self, worker: ProjectWorker):
        """Start a new worker (cancels any running worker first)."""
        if self.current_worker is not None and self.current_thread is not None:
            for connection in self._quit_connections:
                QObject.disconnect(connection)
            self.current_worker.cancel()
            self.current_thread.quit()
            self.current_thread.wait()

        thread = QThread()
        self.current_thread = thread
        self.current_worker = worker
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        self._quit_connections = [
            signal.connect(thread.quit)
            for signal in (worker.finished, worker.error, worker.cancelled)
        ]
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup(worker, thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def cancel(self):
        """Cancel current worker if any."""
        if self.current_worker:
            self.current_worker.cancel()

    def request_shutdown(self) -> None:
        """Ask the managed worker and thread to finish without blocking the UI."""
        self.cancel()
        if self.current_thread and self.current_thread.isRunning():
            self.current_thread.requestInterruption()
            self.current_thread.quit()

    def is_running(self) -> bool:
        """Check if a worker is currently running."""
        return self.current_thread is not None and self.current_thread.isRunning()

    def _cleanup(self, worker: ProjectWorker, thread: QThread) -> None:
        """Release references only if this completion still owns the manager."""
        if self.current_worker is not worker or self.current_thread is not thread:
            return
        self.current_thread = None
        self.current_worker = None
        self._quit_connections = []

    def __del__(self):
        """Ensure thread is cleaned up on manager deletion."""
        if self.current_thread and self.current_thread.isRunning():
            if self.current_worker:
                self.current_worker.cancel()
            self.current_thread.quit()
            self.current_thread.wait()
