"""
download_glove.py - downloads GloVe (glove.6B.zip, ~860 MB) and extracts ONLY the
300-dimensional file into data/glove/.

Several mirrors are tried in order. If every download fails, the script tells you
how to download the file manually in your browser.

Run:  python -m src.download_glove
"""
import sys
import urllib.request
import zipfile

from src import config
from src.utils import ensure_dirs

CHUNK = 1024 * 1024  # read 1 MB at a time


def download(url, dest, timeout=30):
    """Stream `url` into `dest`, printing progress. Raises on any network problem."""
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({100 * done / total:5.1f}%)",
                      end="", flush=True)
            else:
                print(f"\r  {done / 1e6:7.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)  # only a COMPLETE download gets the final name


def main():
    ensure_dirs()
    if config.GLOVE_FILE.exists():
        print(f"Already exists: {config.GLOVE_FILE}")
        return

    zip_path = config.GLOVE_DIR / "glove.6B.zip"
    if not zip_path.exists():
        for url in config.GLOVE_URLS:
            print(f"Trying: {url}")
            try:
                download(url, zip_path)
                break
            except Exception as err:
                print(f"  failed: {err}")
                zip_path.with_suffix(".part").unlink(missing_ok=True)
        else:
            print("\nAll automatic downloads failed. Download manually in your browser:\n"
                  f"  {config.GLOVE_URLS[0]}\n"
                  f"then save the file as:\n  {zip_path}\n"
                  "and run this command again (it will extract it for you).")
            sys.exit(1)

    print("Extracting glove.6B.300d.txt ...")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("glove.6B.300d.txt", config.GLOVE_DIR)
    except zipfile.BadZipFile:
        zip_path.unlink()
        print("The zip file was damaged (incomplete download). It was deleted - run again.")
        sys.exit(1)
    zip_path.unlink()  # remove the big zip to save disk space
    print(f"Done: {config.GLOVE_FILE}")


if __name__ == "__main__":
    main()
