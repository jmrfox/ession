"""Read small parts of large files on the DANDI and EMBER archives.

DANDI and EMBER are public archives of neuroscience recordings. Their
files use NWB (Neurodata Without Borders), which is a layout inside HDF5,
a file format that keeps many named tables in one file. A web server can
send any range of bytes of a file, so a table can be read without
downloading the rest.

:class:`RangeFile` looks like an ordinary open file to ``h5py`` (the
library that reads HDF5) and fetches the bytes that are asked for.
:class:`Budget` counts every byte received, keeps the total on disk, and
refuses a request that would pass the limit.
"""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

ARCHIVES = {
    "dandi": "https://api.dandiarchive.org/api",
    "ember": "https://api-dandi.emberarchive.org/api",
}
"""Both archives run the same server program, so one reader serves both."""

LIMIT_BYTES = 500_000_000
BLOCK = 64 * 1024
"""Bytes are fetched in whole blocks of this size and kept in memory."""


class BudgetExceeded(RuntimeError):
    """A request would pass the transfer limit. Nothing was requested."""


class Budget:
    """Counts bytes received, over all runs that share the same ledger file.

    The count covers the content of the replies. It does not include the
    headers and encryption of the connection, which add a little.

    Every reply adds one line to the ledger, and the total is read from
    the ledger before every request. Programs that run at the same time
    therefore see each other's transfers. Only requests that are under
    way at the same moment are not yet known to each other.
    """

    def __init__(self, ledger: str | Path | None = None, limit: int = LIMIT_BYTES) -> None:
        self.ledger = Path(ledger) if ledger else None
        self.limit = limit
        self._own: list[tuple[str, int]] = []

    @property
    def spent(self) -> dict[str, int]:
        """Bytes received so far, for each file."""
        entries = self._own
        if self.ledger:
            text = self.ledger.read_text(encoding="utf-8") if self.ledger.exists() else ""
            entries = [json.loads(line) for line in text.splitlines()]
        out: dict[str, int] = {}
        for label, size in entries:
            out[label] = out.get(label, 0) + size
        return out

    @property
    def total(self) -> int:
        return sum(self.spent.values())

    def check(self, size: int) -> None:
        total = self.total
        if total + size > self.limit:
            raise BudgetExceeded(
                f"{size:,} more bytes would pass the limit of {self.limit:,} "
                f"({total:,} are already used)."
            )

    def add(self, label: str, size: int) -> None:
        if self.ledger:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a", encoding="utf-8") as file:
                file.write(json.dumps([label, size]) + "\n")
        else:
            self._own.append((label, size))


API_REPLY_LIMIT = 5_000_000


def _get_json(url: str, budget: Budget) -> dict:
    budget.check(API_REPLY_LIMIT)
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        body = reply.read(API_REPLY_LIMIT)
    budget.add("archive descriptions", len(body))
    return json.loads(body)


def find_file(archive: str, dandiset: str, version: str, path: str, budget: Budget) -> dict:
    """The archive's record of one file, with its ``size`` and ``url``."""
    base = ARCHIVES[archive]
    query = urllib.parse.urlencode({"path": path})
    listing = f"{base}/dandisets/{dandiset}/versions/{version}/assets/?{query}"
    found = [a for a in _get_json(listing, budget)["results"] if a["path"] == path]
    if not found:
        raise FileNotFoundError(f"{path} is not in {dandiset} version {version}")
    return {**found[0], "url": f"{base}/assets/{found[0]['asset_id']}/download/"}


class RangeFile(io.RawIOBase):
    """A remote file, read only, of which only the needed blocks are fetched."""

    def __init__(self, url: str, size: int, budget: Budget, label: str, block: int = BLOCK) -> None:
        super().__init__()
        self.url, self.size, self.budget, self.label, self.block = url, size, budget, label, block
        self.position = 0
        self.received = 0
        self.requests = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position,
                                  io.SEEK_END: self.size}[whence]
        return self.position

    def _request(self, start: int, end: int) -> bytes:
        """Bytes ``start`` to ``end`` (not included) of the file."""
        self.budget.check(end - start)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            # Without this check a server that ignores the range would
            # send the whole file.
            if reply.status != 206:
                raise OSError(f"The server does not send parts of files (status {reply.status}).")
            self.url = reply.url  # skip the redirect the next time
            body = reply.read(end - start)
        self.requests += 1
        self.received += len(body)
        self.budget.add(self.label, len(body))
        if len(body) != end - start:
            raise OSError(f"Expected {end - start} bytes and received {len(body)}.")
        return body

    def _fetch(self, first: int, last: int) -> None:
        """Get blocks ``first`` to ``last``, joining neighbours into one request."""
        number = first
        while number <= last:
            if number in self._blocks:
                number += 1
                continue
            stop = number
            while stop <= last and stop not in self._blocks:
                stop += 1
            start = number * self.block
            body = self._request(start, min(stop * self.block, self.size))
            for i in range(number, stop):
                at = i * self.block - start
                self._blocks[i] = body[at : at + self.block]
            number = stop

    def readinto(self, buffer) -> int:
        count = max(0, min(len(buffer), self.size - self.position))
        if count == 0:
            return 0
        first, last = self.position // self.block, (self.position + count - 1) // self.block
        self._fetch(first, last)
        joined = b"".join(self._blocks[i] for i in range(first, last + 1))
        at = self.position - first * self.block
        buffer[:count] = joined[at : at + count]
        self.position += count
        return count


def open_nwb(archive: str, dandiset: str, version: str, path: str, budget: Budget):
    """Open a remote NWB file. Returns ``(h5py.File, RangeFile, record)``."""
    import h5py  # only needed to read from the archives

    record = find_file(archive, dandiset, version, path, budget)
    remote = RangeFile(record["url"], record["size"], budget, f"{archive}:{dandiset}/{path}")
    return h5py.File(remote, "r"), remote, record
