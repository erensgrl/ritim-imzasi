"""Downloads the CMU Keystroke Dynamics CSV and checks its MD5 (contract 1).

Usage: python -m scripts.download_cmu
"""

import hashlib
import logging
import sys
import urllib.request
from pathlib import Path

from src.utils.paths import CMU_CSV

logger = logging.getLogger(__name__)

CMU_URL: str = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
CMU_MD5: str = "470235f96568f28f9ea0da62234ec857"


def md5_of(path: Path) -> str:
    """Returns the hex MD5 digest of a file.

    Args:
        path: File to hash.

    Returns:
        32-character lowercase hex digest.
    """
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_md5: str) -> Path:
    """Downloads ``url`` to ``dest`` unless a file with the right MD5 is already there.

    The download goes to ``dest`` + ``.part`` first and is moved into place only if the MD5
    matches, so a bad file is never left at ``dest``.

    Args:
        url: Source URL.
        dest: Target file.
        expected_md5: Expected hex MD5 digest.

    Returns:
        ``dest``.

    Raises:
        ValueError: If the downloaded file's MD5 does not match.
    """
    if dest.exists() and md5_of(dest) == expected_md5:
        logger.info("%s already present, MD5 OK", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    logger.info("Downloading %s", url)
    urllib.request.urlretrieve(url, part)  # noqa: S310 - fixed https URL from the contract
    actual = md5_of(part)
    if actual != expected_md5:
        part.unlink()
        raise ValueError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {actual}")
    part.replace(dest)
    return dest


def main() -> int:
    """Command-line entry point; returns the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        path = download(CMU_URL, CMU_CSV, CMU_MD5)
    except (ValueError, OSError) as err:  # OSError covers network errors (URLError)
        logger.error("%s", err)
        return 1
    print(f"OK: {path.relative_to(CMU_CSV.parents[2])} (MD5 {CMU_MD5})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
