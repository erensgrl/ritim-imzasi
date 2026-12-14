"""Pins the project's top-level packages in requirements.txt. Owner: A1 (Ahmet).

    python -m scripts.freeze_requirements

Writes name==installed_version for each package below. PyTorch is deliberately excluded (it is
installed separately, CPU or CUDA build). Only top-level packages are pinned, so the file also
installs on other operating systems (e.g. a Windows freeze still works on Ubuntu CI).
"""

from importlib.metadata import PackageNotFoundError, version

from src.utils.paths import ROOT

PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "pyyaml",
    "flask",
    "tqdm",
    "jupyter",
    "pytest",
    "ruff",
]

HEADER = (
    "# Pinned with: python -m scripts.freeze_requirements\n"
    "# PyTorch is NOT listed here; install it separately (see README).\n"
)


def main() -> None:
    lines = []
    for name in PACKAGES:
        try:
            lines.append(f"{name}=={version(name)}")
        except PackageNotFoundError as err:
            raise SystemExit(f"{name} is not installed; pip install {name} first") from err
    (ROOT / "requirements.txt").write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
