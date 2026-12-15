"""Live demo (C6). Run ``python -m demo.app`` and open http://127.0.0.1:5001.

The model is reached only through ``src.inference.DemoModel`` (contract 5.8). Enrolled
names and templates live in memory only and are never written to disk. The page works
offline: every asset is served from ``demo/static/``.
"""

import logging

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from src.data.events import events_to_sequence
from src.utils.paths import DEMO_DIR

logger = logging.getLogger(__name__)

HOST: str = "127.0.0.1"
PORT: int = 5001
STATIC_DIR = DEMO_DIR / "static"
ENROLL_ATTEMPTS: int = 10  # contract 5.8: 10 event lists -> template
MAX_NAME_LEN: int = 30

# Fragment of an events_to_sequence error (checked in order) -> message for the Turkish page.
ERROR_TEXT: tuple[tuple[str, str], ...] = (
    ("Backspace", "Silme tuşu kullanıldı"),
    ("Wrong key order", "Tuşların sırası yanlış"),
    ("Wrong key", "Parolada olmayan bir tuşa basıldı"),
    ("Expected 11 keys", "Parola eksik ya da fazla yazıldı"),
    ("Missing up", "Bir tuş bırakılmadan deneme bitti"),
    ("missing down", "Bir tuş, kayıt başlamadan önce basılmıştı"),
    ("more than once", "Aynı tuşa iki kez basıldı"),
)


def explain(exc: ValueError) -> str:
    """Turkish message for an invalid attempt (``events_to_sequence`` raises in English).

    Args:
        exc: Error raised by ``events_to_sequence``.

    Returns:
        A short Turkish sentence for the page.
    """
    text = str(exc)
    for fragment, message in ERROR_TEXT:
        if fragment in text:
            return message
    return "Deneme okunamadı"


def load_model() -> object:
    """Loads the frozen model and the demo threshold (``DemoModel`` defaults)."""
    from src.inference import DemoModel

    return DemoModel()


def create_app(model: object | None = None) -> Flask:
    """Builds the Flask application.

    Args:
        model: Object with ``DemoModel``'s ``enroll``, ``verify`` and ``threshold``;
            the real ``DemoModel`` is loaded when None.

    Returns:
        The app.
    """
    app = Flask(__name__, static_folder=None)
    model = model if model is not None else load_model()
    users: dict[str, dict] = {}  # name -> {"template": ..., "rhythm": {...}}; memory only

    def bad(message: str, code: int = 400) -> tuple[Response, int]:
        return jsonify({"error": message}), code

    def to_sequence(events: object) -> np.ndarray:
        """(11, 3) sequence of one attempt; raises ValueError on an invalid attempt."""
        if not isinstance(events, list):
            raise ValueError("Malformed attempt: not a list of events")
        return events_to_sequence(events)

    @app.get("/")
    def index() -> Response:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name: str) -> Response:
        return send_from_directory(STATIC_DIR, name)

    @app.get("/api/info")
    def info() -> Response:
        threshold_info = getattr(model, "threshold_info", {})
        return jsonify(
            {"threshold": float(model.threshold), "source": threshold_info.get("source", "")}
        )

    @app.post("/api/check")
    def check() -> Response | tuple[Response, int]:
        try:
            to_sequence((request.get_json(silent=True) or {}).get("events"))
        except ValueError as exc:
            return bad(explain(exc))
        return jsonify({"ok": True})

    @app.post("/api/enroll")
    def enroll() -> Response | tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()[:MAX_NAME_LEN]
        attempts = data.get("attempts")
        if not name:
            return bad("Ad boş olamaz")
        if not isinstance(attempts, list) or len(attempts) != ENROLL_ATTEMPTS:
            return bad(f"{ENROLL_ATTEMPTS} deneme gerekli")
        try:
            seqs = np.stack([to_sequence(a) for a in attempts])
            template = model.enroll(attempts)
        except ValueError as exc:
            return bad(explain(exc))
        mean = seqs.mean(axis=0)
        users[name] = {
            "template": template,
            "rhythm": {"H": mean[:, 0].tolist(), "DD": mean[:, 1].tolist()},
        }
        logger.info("Enrolled %r (%d users in memory)", name, len(users))
        return jsonify({"ok": True, "users": sorted(users)})

    @app.get("/api/users")
    def list_users() -> Response:
        return jsonify({"users": sorted(users)})

    @app.get("/api/rhythm")
    def rhythm() -> Response | tuple[Response, int]:
        user = users.get(request.args.get("name", ""))
        if user is None:
            return bad("Kullanıcı yok", 404)
        return jsonify(user["rhythm"])

    @app.post("/api/verify")
    def verify() -> Response | tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        user = users.get(str(data.get("name", "")))
        if user is None:
            return bad("Kullanıcı kayıtlı değil")
        events = data.get("events")
        try:
            to_sequence(events)
            result = model.verify(user["template"], events)
        except ValueError as exc:
            return bad(explain(exc))
        return jsonify(
            {
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "accept": bool(result["accept"]),
            }
        )

    return app


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    create_app().run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
