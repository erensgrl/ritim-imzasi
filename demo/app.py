"""Live demo (task C6). Run: python -m demo.app  ->  http://127.0.0.1:5001

The model is reached ONLY through ``src.inference.DemoModel`` (contract 5.8). Enrolled
names and templates live in memory only and are never written to disk.
Set DEMO_FAKE=1 to use the local stand-in ``demo/fake_model.py`` (not part of the PR).
"""

from __future__ import annotations

import logging
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from src.data.events import events_to_sequence
from src.utils.paths import ROOT

logger = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 5001
STATIC_DIR = ROOT / "demo" / "static"
SHARED_DIR = ROOT / "collector" / "static"  # reuse the C2 recorder and styles
ENROLL_ATTEMPTS = 10  # contract 5.8: 10 event lists -> template
MAX_NAME_LEN = 30


def load_model() -> object:
    """Returns a DemoModel (or the local fake when DEMO_FAKE=1)."""
    if os.environ.get("DEMO_FAKE") == "1":
        from demo.fake_model import DemoModel

        logger.warning("Using the FAKE DemoModel (development only).")
    else:
        from src.inference import DemoModel
    return DemoModel()


def create_app(model: object | None = None) -> Flask:
    """Builds the Flask application.

    Args:
        model: Object with DemoModel's ``enroll``/``verify``; loaded when None.
    """
    app = Flask(__name__, static_folder=None)
    model = model if model is not None else load_model()
    users: dict[str, dict] = {}  # name -> {"template": ..., "rhythm": {...}}; memory only

    def bad(msg: str, code: int = 400):
        return jsonify({"error": msg}), code

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name: str):
        return send_from_directory(STATIC_DIR, name)

    @app.get("/shared/<path:name>")
    def shared_files(name: str):
        return send_from_directory(SHARED_DIR, name)

    @app.post("/api/check")
    def check():
        events = (request.get_json(silent=True) or {}).get("events")
        try:
            events_to_sequence(events if isinstance(events, list) else [])
        except ValueError as exc:
            return bad(str(exc))
        return jsonify({"ok": True})

    @app.post("/api/enroll")
    def enroll():
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()[:MAX_NAME_LEN]
        attempts = data.get("attempts")
        if not name:
            return bad("Ad boş olamaz")
        if not isinstance(attempts, list) or len(attempts) != ENROLL_ATTEMPTS:
            return bad(f"{ENROLL_ATTEMPTS} deneme gerekli")
        try:
            seqs = np.stack([events_to_sequence(a) for a in attempts])
        except ValueError as exc:
            return bad(str(exc))
        template = model.enroll(attempts)
        mean = seqs.mean(axis=0)
        users[name] = {
            "template": template,
            "rhythm": {"H": mean[:, 0].tolist(), "DD": mean[:, 1].tolist()},
        }
        return jsonify({"ok": True, "users": sorted(users)})

    @app.get("/api/users")
    def list_users():
        return jsonify({"users": sorted(users)})

    @app.get("/api/rhythm")
    def rhythm():
        user = users.get(request.args.get("name", ""))
        if user is None:
            return bad("Kullanıcı yok", 404)
        return jsonify(user["rhythm"])

    @app.post("/api/verify")
    def verify():
        data = request.get_json(silent=True) or {}
        user = users.get(str(data.get("name", "")))
        if user is None:
            return bad("Kullanıcı kayıtlı değil")
        events = data.get("events")
        try:
            events_to_sequence(events if isinstance(events, list) else [])
        except ValueError as exc:
            return bad(str(exc))
        result = model.verify(user["template"], events)
        return jsonify(
            {
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "accept": bool(result["accept"]),
            }
        )

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    create_app().run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
