"""Read members of a remote ZIP over HTTP Range requests (no full download)."""
import io
import urllib.request


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, size=None, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        self.size = size if size is not None else self._head()
        self._cache = {}

    def _head(self):
        req = urllib.request.Request(self.url, headers={'Range': 'bytes=0-0', 'User-Agent': 'remote-zip'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers['Content-Range'].split('/')[-1])

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'remote-zip'})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except OSError:
                if attempt == 3:
                    raise

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            b = self.pos // self.block
            if b not in self._cache:
                if len(self._cache) > 64:
                    self._cache.clear()
                s = b * self.block
                self._cache[b] = self._fetch(s, min(s + self.block, self.size) - 1)
            chunk = self._cache[b][self.pos - b * self.block:][:n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)
