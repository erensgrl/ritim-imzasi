"""Browser-based keystroke collector (task C2). Run: python -m collector.app"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from src.data.events import events_to_sequence
from src.utils.paths import DATA_COLLECTED, ROOT, SPLITS_FILE

logger = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 5000
STATIC_DIR = ROOT / "collector" / "static"
RAW_DIR = DATA_COLLECTED / "raw"
MAX_PARTICIPANTS = 15  # u01..u15
MIMIC_ATTEMPTS = 10  # recorded mimic attempts per target (task C2)
MIMIC_PRACTICE = 5  # unrecorded warm-up attempts per target (task C2)
UID_RE = re.compile(r"^u\d{2}$")


def load_protocol() -> dict:
    """Returns the ``collected_protocol`` block of splits.json."""
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["collected_protocol"]


def mode_prefix(mode: str, target: str) -> str:
    """File prefix of contract 4.5: ``genuine`` or ``mimic-<target>``."""
    return "genuine" if mode == "genuine" else f"mimic-{target}"


def attempt_files(uid: str, mode: str, target: str) -> list[Path]:
    """Sorted list of saved attempt files for one participant/mode/target."""
    folder = RAW_DIR / uid
    if not folder.is_dir():
        return []
    return sorted(folder.glob(f"{mode_prefix(mode, target)}_[0-9][0-9].json"))


def attempt_limit(mode: str, protocol: dict) -> int:
    """Number of recorded attempts for a mode (genuine: 30, mimic: 10)."""
    return int(protocol["genuine_probe_reps"][1]) if mode == "genuine" else MIMIC_ATTEMPTS


def leaked_rhythm(target: str, protocol: dict) -> dict[str, list[float]] | None:
    """Mean H and DD (seconds) of the target's leaked genuine reps, or None if missing.

    Returns:
        {"H": 11 floats, "DD": 11 floats (DD[0] = 0)} in seconds.
    """
    first, last = protocol["leaked_reps"]
    seqs = []
    for rep in range(first, last + 1):
        path = RAW_DIR / target / f"genuine_{rep:02d}.json"
        if not path.is_file():
            return None
        events = json.loads(path.read_text(encoding="utf-8"))["events"]
        seqs.append(events_to_sequence(events))
    mean = np.stack(seqs).mean(axis=0)
    return {"H": mean[:, 0].tolist(), "DD": mean[:, 1].tolist()}


def create_app() -> Flask:
    """Builds the Flask application."""
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    protocol = load_protocol()

    def bad(msg: str, code: int = 400):
        return jsonify({"error": msg}), code

    def parse_selection(data: dict) -> tuple[str, str, str] | str:
        uid, mode = str(data.get("uid", "")), str(data.get("mode", ""))
        target = uid if mode == "genuine" else str(data.get("target", ""))
        if not UID_RE.match(uid):
            return "Geçersiz katılımcı kimliği"
        if mode not in ("genuine", "mimic"):
            return "Geçersiz mod"
        if mode == "mimic" and (target not in protocol["targets"] or target == uid):
            return "Geçersiz hedef"
        return uid, mode, target

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/config")
    def config():
        return jsonify(
            {
                "targets": protocol["targets"],
                "max_participants": MAX_PARTICIPANTS,
                "mimic_practice": MIMIC_PRACTICE,
            }
        )

    @app.get("/api/progress")
    def progress():
        sel = parse_selection(request.args)
        if isinstance(sel, str):
            return bad(sel)
        uid, mode, target = sel
        return jsonify(
            {"saved": len(attempt_files(uid, mode, target)), "limit": attempt_limit(mode, protocol)}
        )

    @app.get("/api/rhythm")
    def rhythm():
        target = request.args.get("target", "")
        if target not in protocol["targets"]:
            return bad("Geçersiz hedef")
        result = leaked_rhythm(target, protocol)
        if result is None:
            return bad("Hedefin sızan örnekleri yok", 404)
        return jsonify(result)

    @app.post("/api/attempt")
    def attempt():
        data = request.get_json(silent=True) or {}
        sel = parse_selection(data)
        if isinstance(sel, str):
            return bad(sel)
        uid, mode, target = sel
        events = data.get("events")
        if not isinstance(events, list):
            return bad("Olay listesi yok")
        try:
            events_to_sequence(events)
        except ValueError as exc:
            return bad(str(exc))
        if data.get("practice") and mode == "mimic":
            return jsonify({"saved": False})

        existing = attempt_files(uid, mode, target)
        if len(existing) >= attempt_limit(mode, protocol):
            return bad("Bu oturum tamamlandı")
        nn = len(existing) + 1
        record = {
            "uid": uid,
            "mode": mode,
            "target": target,
            "attempt": nn,
            "created": datetime.now().isoformat(timespec="seconds"),  # noqa: DTZ005 (local time, contract 4.5)
            "events": [
                {
                    "key": str(e["key"]),
                    "code": str(e.get("code", "")),
                    "type": str(e["type"]),
                    "t_ms": float(e["t_ms"]),
                }
                for e in events
            ],
        }
        path = RAW_DIR / uid / f"{mode_prefix(mode, target)}_{nn:02d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        logger.info("Saved %s", path.relative_to(ROOT))
        return jsonify({"saved": True, "attempt": nn})

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    create_app().run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
