"""On-board storage policy for representative imagery.

Metrics and matches blobs are tiny and are ALWAYS downlinked -- they never touch
this store and are never evicted. Evidence imagery (1-2 best-evidence annotated
pairs per burst) is large, so it lives in a ring buffer with a HARD mission-level
cap, doubling as the downlink layer-3 AUTO-DOWNLOAD QUEUE: small re-encoded
downlink copies (``queue=1``) drain FIFO on every pass (``pending`` ->
``Downlink.send_blob``) and are freed (``release``) only when the radio confirms
reception (ACK). Without ACK they stay, marked ``sent``, until recency eviction
claims them -- or until a ground ``requeue`` uplink command re-enqueues them
(covers passes cut before any ACK). Full-resolution originals are stored with
``queue=0`` (on-request: the ground requeues them by name).

Eviction when adding over ``storage_cap_gb``: oldest already-sent images go
first (their bits already left the spacecraft); if none, the oldest NOT-yet-
downlinked image is dropped -- i.e. when imagery is produced faster than it can
be downlinked, the queue sheds its oldest pending entry and never blocks.

Deterministic: insertion order rules, tracked in a sidecar index so both the
eviction policy and the FIFO queue survive restarts.
"""
from __future__ import annotations

import csv
import os
from typing import List


class ImageRingBuffer:
    """Fixed-byte-budget image store; overwrites the oldest when full."""

    def __init__(self, out_dir: str, cap_gb: float):
        self.dir = out_dir
        self.cap_bytes = int(float(cap_gb) * (1024 ** 3))
        self.index_path = os.path.join(out_dir, "index.csv")
        os.makedirs(out_dir, exist_ok=True)
        self._entries: List[dict] = self._load_index()

    def _load_index(self) -> List[dict]:
        if not os.path.exists(self.index_path):
            return []
        with open(self.index_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:                      # older indexes lack the queue flags
            r.setdefault("sent", "0")
            r.setdefault("queue", "1")
        # keep only entries whose file still exists
        return [r for r in rows if os.path.exists(os.path.join(self.dir, r["file"]))]

    def _save_index(self) -> None:
        with open(self.index_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh,
                               fieldnames=["file", "bytes", "sent", "queue", "meta"])
            w.writeheader()
            w.writerows(self._entries)

    @property
    def total_bytes(self) -> int:
        return sum(int(e["bytes"]) for e in self._entries)

    def add(self, filename: str, data: bytes, meta: str = "",
            queue: bool = True) -> bool:
        """Store one JPEG. Evicts until it fits under the cap: oldest already-
        sent first, then the oldest not-yet-downlinked (see module docstring).

        ``queue=False`` keeps the image out of the auto-download FIFO (the
        on-request full-resolution originals); it can still be requested from
        the ground via the ``requeue`` uplink command.

        Returns False (without writing) only if a single image exceeds the whole
        cap -- in that case imagery is simply skipped; metrics are unaffected.
        """
        n = len(data)
        if n > self.cap_bytes:
            return False
        while self._entries and self.total_bytes + n > self.cap_bytes:
            i = next((i for i, e in enumerate(self._entries)
                      if e.get("sent") == "1"), 0)
            old = self._entries.pop(i)
            try:
                os.remove(os.path.join(self.dir, old["file"]))
            except OSError:
                pass
        with open(os.path.join(self.dir, filename), "wb") as fh:
            fh.write(data)
        self._entries.append({"file": filename, "bytes": n, "sent": "0",
                              "queue": "1" if queue else "0", "meta": meta})
        self._save_index()
        return True

    # -- downlink layer 3: FIFO auto-download queue -----------------------------
    def pending(self) -> List[str]:
        """Queued filenames not yet downlinked, oldest first (the FIFO queue)."""
        return [e["file"] for e in self._entries
                if e.get("queue") == "1" and e.get("sent") != "1"]

    def requeue(self, filenames: List[str] | None = None) -> int:
        """Uplink command: put images back on the FIFO queue.

        ``filenames=None`` re-queues every already-sent queued entry (recovers
        a pass cut before any ACK). Explicit ``filenames`` also enqueue
        on-request originals (``queue=0``) -- this IS the on-request mechanism.
        Returns how many entries were (re-)queued.
        """
        n = 0
        for e in self._entries:
            if filenames is None:
                if e.get("queue") == "1" and e.get("sent") == "1":
                    e["sent"] = "0"
                    n += 1
            elif e["file"] in filenames:
                if e.get("sent") == "1" or e.get("queue") != "1":
                    n += 1
                e["sent"], e["queue"] = "0", "1"
        if n:
            self._save_index()
        return n

    def read(self, filename: str) -> bytes:
        with open(os.path.join(self.dir, filename), "rb") as fh:
            return fh.read()

    def mark_sent(self, filename: str) -> None:
        """Record a no-ACK transmission: dequeued, but kept until evicted."""
        for e in self._entries:
            if e["file"] == filename:
                e["sent"] = "1"
        self._save_index()

    def release(self, filename: str) -> None:
        """Free one image after the radio CONFIRMED reception (ACK)."""
        self._entries = [e for e in self._entries if e["file"] != filename]
        try:
            os.remove(os.path.join(self.dir, filename))
        except OSError:
            pass
        self._save_index()
