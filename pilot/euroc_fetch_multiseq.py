# -*- coding: utf-8 -*-
"""Selective download of EuRoC sequences from remote zip archives (HTTP Range).

The GlowBond/EuRoC_MAV_Dataset mirror on hf-mirror stores each machine-room /
vicon-room as one large zip. We read the zip central directory over HTTP Range
requests and stream-decompress only the needed .bag entries, avoiding a full
multi-GB zip download.

Usage: python pilot/euroc_fetch_multiseq.py [--out DIR] [--threads N]
"""
import argparse
import io
import os
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://hf-mirror.com/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/"
TARGETS = [
    ("machine_hall.zip", "machine_hall/MH_02_easy/MH_02_easy.bag", "MH_02_easy.bag"),
    ("machine_hall.zip", "machine_hall/MH_03_medium/MH_03_medium.bag", "MH_03_medium.bag"),
    ("vicon_room1.zip", "vicon_room1/V1_01_easy/V1_01_easy.bag", "V1_01_easy.bag"),
]
UA = {"User-Agent": "Mozilla/5.0"}
CHUNK = 8 * 1024 * 1024  # read-ahead chunk per range request


def resolve(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.geturl(), int(r.headers.get("Content-Length", "0"))


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, resolve_url, chunk=CHUNK):
        self.resolve_url = resolve_url
        self.url, self.size = resolve(resolve_url)
        self.chunk = chunk
        self.pos = 0
        self.buf = b""
        self.buf_start = 0
        self.reqs = 0
        self.lock = threading.Lock()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.size + off
        else:
            raise ValueError("bad whence")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _refresh(self):
        try:
            self.url, _ = resolve(self.resolve_url)
        except Exception as e:  # pragma: no cover
            print("[warn] refresh url failed:", e, file=sys.stderr)

    def _range(self, start, n):
        err = None
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    self.url, headers={**UA, "Range": f"bytes={start}-{start + n - 1}"}
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if len(data) != n:
                    raise IOError(f"short read {len(data)} != {n}")
                self.reqs += 1
                return data
            except Exception as e:
                err = e
                if attempt in (2, 5, 8):
                    self._refresh()
                time.sleep(min(20, 2 ** min(attempt, 5)))
        raise err

    def _fill(self):
        n = min(self.chunk, self.size - self.pos)
        self.buf = self._range(self.pos, n)
        self.buf_start = self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        # if request is larger than the cached region, cap to one chunk read
        if not (self.buf_start <= self.pos < self.buf_start + len(self.buf)):
            self._fill()
        end_buf = self.buf_start + len(self.buf)
        avail = end_buf - self.pos
        if avail <= 0:
            self._fill()
            end_buf = self.buf_start + len(self.buf)
            avail = end_buf - self.pos
        take = min(n, avail)
        data = self.buf[self.pos - self.buf_start : self.pos - self.buf_start + take]
        self.pos += take
        return data


def fetch_one(seq_zip, entry, out_name, out_dir):
    dst = Path(out_dir) / out_name
    tmp = dst.with_suffix(dst.suffix + ".part")
    resolve_url = BASE + seq_zip
    t0 = time.time()
    print(f"[start] {out_name} from {seq_zip}/{entry}", flush=True)
    rf = HTTPRangeFile(resolve_url)
    z = zipfile.ZipFile(rf)
    info = z.getinfo(entry)
    total = info.file_size
    if dst.exists() and dst.stat().st_size == total:
        print(f"[skip] {out_name} already complete ({total} B)", flush=True)
        return
    with z.open(info) as src, open(tmp, "wb") as dstf:
        done = 0
        last_print = 0
        while True:
            block = src.read(4 * 1024 * 1024)
            if not block:
                break
            dstf.write(block)
            done += len(block)
            if done - last_print >= 200 * 1024 * 1024:
                last_print = done
                el = time.time() - t0
                mbps = done / 1e6 / max(el, 1e-6)
                print(
                    f"[progress] {out_name}: {done/1e6:.0f}/{total/1e6:.0f} MB "
                    f"({100*done/total:.1f}%) {mbps:.1f} MB/s reqs={rf.reqs}",
                    flush=True,
                )
    got = tmp.stat().st_size
    if got != total:
        raise IOError(f"size mismatch {out_name}: {got} != {total}")
    os.replace(tmp, dst)
    el = time.time() - t0
    print(f"[done] {out_name}: {total/1e6:.0f} MB in {el/60:.1f} min, reqs={rf.reqs}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\trae-workspace\data\euroc\raw")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    threads = []
    for zname, entry, out_name in TARGETS:
        th = threading.Thread(target=fetch_one, args=(zname, entry, out_name, args.out), daemon=False)
        th.start()
        threads.append(th)
        while sum(t.is_alive() for t in threads) >= args.threads:
            time.sleep(2)
    for th in threads:
        th.join()
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
