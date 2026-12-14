"""Keystroke collector web app (Flask). Owner: C2 (Eren). Contract sections 4.5 and 6.2.

    python -m collector.app      # http://127.0.0.1:5000

Front end: collector/static/ (plain HTML, CSS, JS; no framework, no CDN). Every attempt is checked
with src.data.events.events_to_sequence before it is saved to
data/collected/raw/<uid>/<mode>_<nn>.json.
"""

PORT = 5000


def main() -> None:
    raise NotImplementedError("C2")


if __name__ == "__main__":
    main()
