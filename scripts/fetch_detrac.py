"""Fetch a few frames per UA-DETRAC sequence without downloading the whole archive.

DETRAC-Images.zip is 9.2 GB. Google Drive serves it with byte ranges, so we
read the zip's central directory over HTTP and pull only the frames we need.
Data goes to data/detrac/ (git-ignored). UA-DETRAC: Wen et al., CVIU 2020.

    python scripts/fetch_detrac.py list
    python scripts/fetch_detrac.py get MVI_20011 MVI_20012 --every 25
"""
import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile

URL = ("https://drive.usercontent.google.com/download"
       "?id=1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm&export=download&confirm=t")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "detrac", "frames")
BLOCK = 1 << 16


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a block cache."""

    def __init__(self, url):
        self.url = url
        # HEAD sometimes answers with an empty HTML page; a 1-byte range is reliable.
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = 0
        self.cache = {}
        self.requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            lo = i * BLOCK
            hi = min(self.size, lo + BLOCK) - 1
            req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (lo, hi)})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = r.read()
                    if len(data) == hi - lo + 1:
                        break
                except OSError:
                    if attempt == 4:
                        raise
                time.sleep(2 ** attempt)
            else:
                raise IOError("short read at %d" % lo)
            self.cache[i] = data
            self.requests += 1
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos, BLOCK)
            chunk = self._block(i)[o:o + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def sequences(names):
    seqs = {}
    for n in names:
        parts = n.strip("/").split("/")
        if n.endswith(".jpg") and len(parts) >= 2:
            seqs.setdefault(parts[-2], []).append(n)
    for v in seqs.values():
        v.sort()
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "get"])
    ap.add_argument("seqs", nargs="*")
    ap.add_argument("--every", type=int, default=25, help="keep every Nth frame (25 = 1 per s)")
    ap.add_argument("--max", type=int, default=40, help="frames per sequence")
    a = ap.parse_args()

    f = RangeFile(URL)
    z = zipfile.ZipFile(f)
    seqs = sequences(z.namelist())
    if a.cmd == "list":
        for k in sorted(seqs):
            print(k, len(seqs[k]))
        print("requests", f.requests, file=sys.stderr)
        return
    for s in a.seqs:
        picks = seqs[s][::a.every][:a.max]
        d = os.path.join(OUT, s)
        os.makedirs(d, exist_ok=True)
        for n in picks:
            dst = os.path.join(d, os.path.basename(n))
            if not os.path.exists(dst):
                with open(dst, "wb") as fh:
                    fh.write(z.read(n))
        print(s, len(picks), "frames, requests so far", f.requests)


if __name__ == "__main__":
    main()
