"""Downloads the CMU keystroke benchmark CSV and checks its MD5. Owner: A1 (Ahmet).

python -m scripts.download_cmu
"""

import hashlib
import logging
import urllib.request

from src.utils.paths import CMU_CSV

URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
MD5 = "470235f96568f28f9ea0da62234ec857"

log = logging.getLogger(__name__)


def md5_of(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    CMU_CSV.parent.mkdir(parents=True, exist_ok=True)
    if CMU_CSV.exists() and md5_of(CMU_CSV) == MD5:
        log.info("Already present and verified: %s", CMU_CSV)
        return
    log.info("Downloading %s", URL)
    tmp = CMU_CSV.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    digest = md5_of(tmp)
    if digest != MD5:
        tmp.unlink()
        raise SystemExit(f"MD5 mismatch: expected {MD5}, got {digest}")
    tmp.replace(CMU_CSV)
    log.info("Saved and verified: %s", CMU_CSV)


if __name__ == "__main__":
    main()
