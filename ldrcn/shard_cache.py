"""Copy the next LMDB shard in the background and keep completed copies."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import perf_counter


def report_shard(name, status, copied, total, elapsed=0.0):
    print(json.dumps(dict(event="shard_cache", name=name, status=status,
                          copied_bytes=copied, total_bytes=total,
                          elapsed_seconds=elapsed)), flush=True)


class ShardCache:
    def __init__(self, directory):
        self.directory = directory
        self.pending = {}
        self.cancel = Event()
        self.worker = ThreadPoolExecutor(max_workers=1) if directory is not None else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cancel.set()
        if self.worker is not None:
            self.worker.shutdown(wait=True, cancel_futures=True)

    def prefetch(self, source):
        if self.worker is not None and source not in self.pending:
            self.pending[source] = self.worker.submit(self._stage, source)

    def get(self, source):
        if self.worker is None:
            return source
        self.prefetch(source)
        return self.pending.pop(source).result()

    def _target(self, source):
        data = source / "data.mdb"
        original = data.stat()
        fingerprint = f"{data.resolve()}:{original.st_size}:{original.st_mtime_ns}"
        key = sha256(fingerprint.encode()).hexdigest()[:24]
        return self.directory / f"{source.name}-{key}" / "data.mdb", original

    @staticmethod
    def _complete(target, size):
        try:
            return target.stat().st_size == size and target.is_file()
        except FileNotFoundError:
            return False

    def is_cached(self, source):
        if self.directory is None:
            return False
        try:
            target, original = self._target(source)
            return self._complete(target, original.st_size)
        except FileNotFoundError:
            return False

    def _stage(self, source):
        data = source / "data.mdb"
        final, original = self._target(source)
        folder = final.parent
        if self._complete(final, original.st_size):
            report_shard(source.name, "hit", original.st_size, original.st_size)
            return folder

        folder.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        copied = 0
        last_report = started
        report_shard(source.name, "copying", copied, original.st_size)
        with NamedTemporaryFile(dir=folder, prefix="partial-", delete=False) as temporary:
            partial = Path(temporary.name)
        try:
            with data.open("rb") as reader, partial.open("wb") as writer:
                while not self.cancel.is_set():
                    chunk = reader.read(8 * 1024**2)
                    if not chunk:
                        break
                    writer.write(chunk)
                    copied += len(chunk)
                    now = perf_counter()
                    if now - last_report >= 1:
                        report_shard(source.name, "copying", copied, original.st_size, now - started)
                        last_report = now
            current = data.stat()
            if self.cancel.is_set():
                report_shard(source.name, "stopped", copied, original.st_size, perf_counter() - started)
                return None
            if (partial.stat().st_size != original.st_size
                    or current.st_size != original.st_size
                    or current.st_mtime_ns != original.st_mtime_ns):
                raise OSError(f"Shard changed or was only partially copied: {source}")
            partial.replace(final)
        except OSError:
            report_shard(source.name, "failed", copied, original.st_size, perf_counter() - started)
            raise
        finally:
            partial.unlink(missing_ok=True)
        report_shard(source.name, "ready", copied, original.st_size, perf_counter() - started)
        return folder
