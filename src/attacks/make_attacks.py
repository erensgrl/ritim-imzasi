"""Builds forgery files. Owner: C4 (Eren). Contract sections 4.3–4.4.

    python -m src.attacks.make_attacks --attack stat --split test

val/test: 50 forgeries per target from the `leaked` samples in splits.json only.
train: 100 forgeries per CMU train user (for A5 adversarial training).
Output: data/attacks/forgery_<stat|gan>_<split>.npz
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate forgery files.")
    parser.add_argument("--attack", required=True, choices=["stat", "gan"])
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.parse_args()
    raise NotImplementedError("C4")


if __name__ == "__main__":
    main()
