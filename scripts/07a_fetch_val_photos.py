"""Download only the 772 validation photos (2 GB) from the 7.6 GB PhenoBench zip.

They sit next to each other in the zip, so one piece of the file plus its index is enough.
Each photo is checked against the checksum stored in the zip while it is unpacked.
Usage: python scripts/07a_fetch_val_photos.py /content
"""
import http.client
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.phenobench.org/data/PhenoBench-v110.zip"
TOTAL = 7630658167
INDEX = 8_000_000  # bytes at the end of the file, enough to hold the list of contents


def fetch(file, start: int, end: int) -> None:
    """Copy bytes start to end (not included) of the remote zip to the same place in a local file."""
    position = start
    for _ in range(20):  # continue from where it stopped if the connection drops
        request = urllib.request.Request(URL, headers={"Range": f"bytes={position}-{end - 1}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                if reply.status != 206 or not reply.headers["Content-Range"].endswith(f"/{TOTAL}"):
                    sys.exit("The dataset file on the website has changed. Stop and check it.")
                while chunk := reply.read(1 << 20):
                    file.seek(position)
                    file.write(chunk)
                    before, position = position, position + len(chunk)
                    if before // 200_000_000 != position // 200_000_000:
                        print(f"{(position - start) / 1e9:.1f} of {(end - start) / 1e9:.1f} GB", flush=True)
        except (OSError, http.client.HTTPException) as error:
            print("connection dropped, trying again:", error, flush=True)
            time.sleep(10)
        if position >= end:
            return
    sys.exit("Download failed. Run this again.")


def main() -> None:
    folder = Path(sys.argv[1])
    part = folder / "pheno_part.zip"
    with open(part, "w+b") as file:
        file.truncate(TOTAL)  # an empty file of the full size; only the pieces we need are filled in
        fetch(file, TOTAL - INDEX, TOTAL)
        with zipfile.ZipFile(file) as index:
            everything = sorted(index.infolist(), key=lambda i: i.header_offset)
            photos = [i for i in everything if i.filename.startswith("PhenoBench/val/images/")]
            later = [i.header_offset for i in everything if i.header_offset > photos[-1].header_offset]
            start, end = photos[0].header_offset, later[0] if later else TOTAL - INDEX
            print(f"{len(photos)} entries, {(end - start) / 1e9:.2f} GB")
            fetch(file, start, end)
            index.extractall(folder, photos)
    part.unlink()
    print(len(list((folder / "PhenoBench/val/images").glob("*.png"))), "validation photos (must be 772)")


if __name__ == "__main__":
    main()
