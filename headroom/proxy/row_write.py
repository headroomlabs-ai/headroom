"""Whether one accounting row has been written, for a caller cut short.

The outcome funnel runs shielded, so a caller cancelled while it awaits a row
cannot tell whether that row will still be written. It hands the funnel a
:class:`RowWrite` through :data:`ROW_WRITE`; the metrics commit it in the same
event-loop step that adds the row to the totals. The caller either sees the row
committed or withdraws it, and a withdrawn row writes nothing when it wakes.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar


class RowWrite:
    def __init__(self) -> None:
        self.committed = False
        self.withdrawn = False

    def withdraw(self) -> bool:
        """Stop the row from being written; ``False`` when it already was."""
        self.withdrawn = not self.committed
        return self.withdrawn


ROW_WRITE: ContextVar[RowWrite | None] = ContextVar("headroom_row_write", default=None)


def stop_if_withdrawn() -> None:
    """End the write, as a cancel would, when its caller withdrew the row."""
    row = ROW_WRITE.get()
    if row is not None and row.withdrawn:
        raise asyncio.CancelledError


def commit_row() -> None:
    """Call right before a row joins the totals, with no await between."""
    stop_if_withdrawn()
    row = ROW_WRITE.get()
    if row is not None:
        row.committed = True
