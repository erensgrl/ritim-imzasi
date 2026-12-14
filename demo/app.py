"""Live demo web app (Flask). Owner: C6 (Eren). Contract sections 5.8 and 6.2.

    python -m demo.app      # http://127.0.0.1:5001

Screens: enroll (10 attempts), login (one attempt, score vs threshold), mimic mode (target rhythm
playback, then an attempt). Talks to the model only through src.inference.DemoModel.
Works offline: all JS and CSS are local.
"""

PORT = 5001


def main() -> None:
    raise NotImplementedError("C6")


if __name__ == "__main__":
    main()
