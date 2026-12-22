"""Pull a subset of ASL Citizen clips out of the 45.9 GB release zip without downloading it.

How it works: the zip stores its table of contents at the end of the file, and the server
supports HTTP Range requests. We wrap the URL in a seekable file object so zipfile reads
only the table of contents (~11 MB) plus the byte ranges of the clips we ask for.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\extract_asl_citizen_clips.py

Inputs : data/raw/asl-citizen/{train,val,test}.csv  (extracted from the same zip earlier)
Outputs: data/raw/asl-citizen/clips/<video file>.mp4
         data/raw/asl-citizen/clips_manifest.csv
Licence: Microsoft Research licence (see data/raw/asl-citizen/use.txt) - non-commercial
         research only, no redistribution. data/ is gitignored; never commit clips.
"""
import argparse
import csv
import io
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import cv2

URL = ("https://download.microsoft.com/download/b/8/8/"
       "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "asl-citizen"
CLIPS = RAW / "clips"
MANIFEST = RAW / "clips_manifest.csv"
SPLITS = ("train", "val", "test")

# ASL Citizen gloss -> the ASL-LEX Code we expect. The script refuses to run if the CSVs
# disagree, so a renumbering can never silently change which sign we pull.
WANT = {
    "SHOULDER2": "K_01_078",  # open-hand variant (ASL-LEX entry `shoulder_3`)
    "COLD": "C_02_068",
    "OLD": "D_01_007",
    "DOWN": "G_03_055",
}


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file, fetched in blocks via Range requests."""

    BLOCK = 1 << 20  # read ahead 1 MiB so zipfile's small reads don't each hit the network

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges") != "bytes":
                sys.exit("Server does not advertise Accept-Ranges: bytes; cannot do partial download.")
        self.pos = 0
        self._buf_start, self._buf = 0, b""
        self.bytes_fetched = 0
        self.requests = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def _fetch(self, start, length):
        end = min(start + length, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                sys.exit(f"Expected 206 Partial Content, got {r.status}")
            data = r.read()
        self.bytes_fetched += len(data)
        self.requests += 1
        return data

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        lo, hi = self._buf_start, self._buf_start + len(self._buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            self._buf_start, self._buf = self.pos, self._fetch(self.pos, max(n, self.BLOCK))
            lo = self._buf_start
        i = self.pos - lo
        out = self._buf[i:i + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def load_rows():
    rows = []
    for split in SPLITS:
        with open(RAW / f"{split}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["Gloss"] in WANT:
                    rows.append({
                        "filename": r["Video file"], "gloss": r["Gloss"],
                        "asl_lex_code": r["ASL-LEX Code"], "signer_id": r["Participant ID"],
                        "split": split,
                    })
    bad = [r for r in rows if r["asl_lex_code"] != WANT[r["gloss"]]]
    if bad:
        sys.exit(f"ASL-LEX Code mismatch, refusing to continue: {bad[:3]}")
    return rows


def verify(path):
    """Decode the whole clip with OpenCV; return (ok, frames, fps, w, h)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, 0, 0, 0, 0
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n > 0, n, fps, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="skip download, just re-check files")
    args = ap.parse_args()

    rows = load_rows()
    CLIPS.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} clips wanted:", dict(Counter(r["gloss"] for r in rows)))

    if not args.verify_only:
        f = HttpRangeFile(URL)
        z = zipfile.ZipFile(f)
        names = {i.filename for i in z.infolist()}
        missing = [r["filename"] for r in rows if "ASL_Citizen/videos/" + r["filename"] not in names]
        if missing:
            sys.exit(f"{len(missing)} clips not in zip, e.g. {missing[:3]}")
        for k, r in enumerate(rows, 1):
            dest = CLIPS / r["filename"]
            if dest.exists():
                continue
            # z.read() checks the stored CRC-32, so a corrupted transfer raises BadZipFile.
            dest.write_bytes(z.read("ASL_Citizen/videos/" + r["filename"]))
            if k % 20 == 0:
                print(f"  {k}/{len(rows)}")
        print(f"network: {f.bytes_fetched / 1e6:.1f} MB in {f.requests} requests "
              f"({100 * f.bytes_fetched / f.size:.2f}% of the archive)")

    bad = []
    for r in rows:
        ok, n, fps, w, h = verify(CLIPS / r["filename"]) if (CLIPS / r["filename"]).exists() else (False, 0, 0, 0, 0)
        r.update(frames=n, fps=round(fps, 2), width=w, height=h)
        if not ok:
            bad.append(r["filename"])

    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "gloss", "asl_lex_code", "signer_id", "split",
                                          "frames", "fps", "width", "height"])
        w.writeheader()
        w.writerows(rows)

    on_disk = len(list(CLIPS.glob("*.mp4")))
    print(f"files on disk: {on_disk} | expected: {len(rows)} | failed to open/decode: {len(bad)}")
    print("per gloss/split:")
    for g in WANT:
        print(f"  {g:10}", dict(Counter(r["split"] for r in rows if r["gloss"] == g)))
    print(f"manifest: {MANIFEST}")
    if bad or on_disk != len(rows):
        sys.exit(f"PROBLEM: {bad}")


if __name__ == "__main__":
    main()
