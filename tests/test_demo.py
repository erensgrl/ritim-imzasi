"""Tests for the live demo app (C6): demo/app.py with a fake model behind its API."""

import numpy as np
import pytest
from flask.testing import FlaskClient

from demo.app import ENROLL_ATTEMPTS, create_app, explain
from src.data.events import EXPECTED_KEYS, events_to_sequence


class FakeModel:
    """Stands in for DemoModel: the score is 1 - mean |H - template H| in seconds."""

    threshold = 0.95
    threshold_info = {"threshold": 0.95, "run_id": "lstm_best", "source": "cmu_val"}

    def enroll(self, attempts: list[list[dict]]) -> object:
        return np.stack([events_to_sequence(a) for a in attempts])[:, :, 0].mean(axis=0)

    def verify(self, template: object, events: list[dict]) -> dict:
        score = 1.0 - float(np.abs(events_to_sequence(events)[:, 0] - template).mean())
        return {"score": score, "threshold": self.threshold, "accept": score >= self.threshold}


def _events(hold_ms: float = 100.0) -> list[dict]:
    events, down_ms = [], 0.0
    for t, key in enumerate(EXPECTED_KEYS):
        browser_key = "R" if key == "r" else key
        down_ms += 200.0 if t > 0 else 0.0
        events.append({"key": browser_key, "code": "", "type": "down", "t_ms": down_ms})
        events.append({"key": browser_key, "code": "", "type": "up", "t_ms": down_ms + hold_ms})
    return events


@pytest.fixture
def client() -> FlaskClient:
    return create_app(model=FakeModel()).test_client()


def _enroll(client: FlaskClient, name: str = "Ahmet") -> None:
    response = client.post(
        "/api/enroll", json={"name": name, "attempts": [_events()] * ENROLL_ATTEMPTS}
    )
    assert response.status_code == 200, response.get_json()


def test_page_and_assets_are_served(client: FlaskClient) -> None:
    for path in ("/", "/static/demo.js", "/static/recorder.js", "/static/style.css"):
        response = client.get(path)
        assert response.status_code == 200, path
        response.close()


def test_info_reports_threshold_and_source(client: FlaskClient) -> None:
    assert client.get("/api/info").get_json() == {"threshold": 0.95, "source": "cmu_val"}


def test_check_accepts_valid_and_explains_invalid(client: FlaskClient) -> None:
    assert client.post("/api/check", json={"events": _events()}).status_code == 200
    bad = _events() + [{"key": "Backspace", "code": "", "type": "down", "t_ms": 5.0}]
    response = client.post("/api/check", json={"events": bad})
    assert response.status_code == 400
    assert response.get_json()["error"] == "Silme tuşu kullanıldı"


def test_enroll_validates_name_and_count(client: FlaskClient) -> None:
    no_name = client.post("/api/enroll", json={"name": " ", "attempts": [_events()] * 10})
    assert no_name.status_code == 400
    too_few = client.post("/api/enroll", json={"name": "A", "attempts": [_events()] * 9})
    assert too_few.status_code == 400


def test_enroll_then_login_and_impostor(client: FlaskClient) -> None:
    _enroll(client)
    assert client.get("/api/users").get_json() == {"users": ["Ahmet"]}
    genuine = client.post("/api/verify", json={"name": "Ahmet", "events": _events()}).get_json()
    assert genuine["accept"] is True and set(genuine) == {"score", "threshold", "accept"}
    slow = client.post("/api/verify", json={"name": "Ahmet", "events": _events(190.0)}).get_json()
    assert slow["accept"] is False


def test_rhythm_is_mean_hold_and_flight(client: FlaskClient) -> None:
    _enroll(client)
    rhythm = client.get("/api/rhythm?name=Ahmet").get_json()
    assert rhythm["H"] == pytest.approx([0.1] * 11)
    assert rhythm["DD"] == pytest.approx([0.0] + [0.2] * 10)
    assert client.get("/api/rhythm?name=Nobody").status_code == 404


def test_verify_unknown_user_and_bad_attempt(client: FlaskClient) -> None:
    assert client.post("/api/verify", json={"name": "X", "events": _events()}).status_code == 400
    _enroll(client)
    short = [e for e in _events() if e["key"] != "Enter"]
    response = client.post("/api/verify", json={"name": "Ahmet", "events": short})
    assert response.status_code == 400
    assert response.get_json()["error"] == "Parola eksik ya da fazla yazıldı"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Wrong key order: ['t']", "Tuşların sırası yanlış"),
        ("Wrong key 'u'.", "Parolada olmayan bir tuşa basıldı"),
        (
            "Key 'a' released without a press (missing down).",
            "Bir tuş, kayıt başlamadan önce basılmıştı",
        ),
        ("Key 'a' pressed more than once.", "Aynı tuşa iki kez basıldı"),
        ("something else", "Deneme okunamadı"),
    ],
)
def test_explain_translates_errors(message: str, expected: str) -> None:
    assert explain(ValueError(message)) == expected
