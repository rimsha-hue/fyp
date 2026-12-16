"""DeployGuard (demo_app/backend/deploy_guard.py): routes, tokens, stream limit. No models or data needed."""
import time

import pytest

jwt = pytest.importorskip("jwt", reason="PyJWT not installed (deploy/requirements-server.txt)")
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402  (installed with PyJWT[crypto])
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient

from demo_app.backend.deploy_guard import DeployGuard, GuardConfig

ENV = ("COACH_ENV", "COACH_API_KEYS", "SUPABASE_JWT_SECRET", "SUPABASE_URL", "COACH_ALLOW_NO_AUTH",
       "COACH_EXPOSE_DEMO_WS", "COACH_MAX_STREAMS")
SECRET = "test-secret-at-least-32-bytes-long-xx"


async def echo_query(request):
    return JSONResponse({"query": str(request.query_params)})


async def ws_echo(ws):
    await ws.accept()
    await ws.send_json({"query": str(ws.query_params)})
    await ws.receive_text()
    await ws.close()


def make_client(monkeypatch, **env) -> TestClient:
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    inner = Starlette(routes=[Route("/", echo_query), Route("/healthz", echo_query),
                              Route("/api/recognize", echo_query, methods=["GET", "POST"]),
                              WebSocketRoute("/ws", ws_echo), WebSocketRoute("/ws/demo", ws_echo)])
    DeployGuard.active_streams = 0
    return TestClient(DeployGuard(inner))


def hs256(**claims) -> str:
    base = {"aud": "authenticated", "exp": int(time.time()) + 600, "sub": "user-1"}
    return jwt.encode({**base, **claims}, SECRET, algorithm="HS256")


def test_no_env_changes_nothing(monkeypatch):
    c = make_client(monkeypatch)
    assert c.get("/").status_code == 200
    assert c.post("/api/recognize?token=x&events=false").json()["query"] == "token=x&events=false"
    with c.websocket_connect("/ws/demo") as ws:
        assert ws.receive_json() == {"query": ""}
        ws.send_text("bye")


def test_production_needs_auth(monkeypatch):
    with pytest.raises(RuntimeError, match="without a token check"):
        make_client(monkeypatch, COACH_ENV="production")
    make_client(monkeypatch, COACH_ENV="production", COACH_ALLOW_NO_AUTH="1")


def test_production_hides_demo_routes(monkeypatch):
    c = make_client(monkeypatch, COACH_ENV="production", COACH_API_KEYS="k1")
    assert c.get("/").status_code == 404
    assert c.get("/static/app.js").status_code == 404
    assert c.get("/healthz").status_code == 200              # no token needed
    with pytest.raises(Exception):
        with c.websocket_connect("/ws/demo", headers={"Authorization": "Bearer k1"}):
            pass


def test_api_key_header_and_query(monkeypatch):
    c = make_client(monkeypatch, COACH_ENV="production", COACH_API_KEYS="k1, k2")
    assert c.post("/api/recognize").status_code == 401
    assert c.post("/api/recognize", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/api/recognize", headers={"Authorization": "Bearer k2"}).status_code == 200
    r = c.post("/api/recognize?token=k1&events=false")
    assert r.status_code == 200 and r.json()["query"] == "events=false"      # token stripped
    with c.websocket_connect("/ws?token=k1&frames=false") as ws:
        assert ws.receive_json() == {"query": "frames=false"}
        ws.send_text("bye")
    with pytest.raises(Exception):
        with c.websocket_connect("/ws?token=bad"):
            pass


def test_supabase_hs256(monkeypatch):
    c = make_client(monkeypatch, COACH_ENV="production", SUPABASE_JWT_SECRET=SECRET)
    ok = {"Authorization": f"Bearer {hs256()}"}
    assert c.post("/api/recognize", headers=ok).status_code == 200
    expired = {"Authorization": f"Bearer {hs256(exp=int(time.time()) - 10)}"}
    assert c.post("/api/recognize", headers=expired).status_code == 401
    wrong_aud = {"Authorization": f"Bearer {hs256(aud='anon')}"}
    assert c.post("/api/recognize", headers=wrong_aud).status_code == 401
    forged = jwt.encode({"aud": "authenticated", "exp": int(time.time()) + 600}, "x" * 40, algorithm="HS256")
    assert c.post("/api/recognize", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_supabase_jwks(monkeypatch):
    url = "https://proj.supabase.co"
    c = make_client(monkeypatch, COACH_ENV="production", SUPABASE_URL=url)
    key = ec.generate_private_key(ec.SECP256R1())

    class Stub:                                      # stands in for PyJWKClient (no network)
        def get_signing_key_from_jwt(self, token):
            return type("K", (), {"key": key.public_key()})()

    c.app.verifier._jwks = Stub()
    claims = {"aud": "authenticated", "exp": int(time.time()) + 600, "iss": f"{url}/auth/v1"}
    good = jwt.encode(claims, key, algorithm="ES256")
    assert c.post("/api/recognize", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    bad_iss = jwt.encode({**claims, "iss": "https://evil/auth/v1"}, key, algorithm="ES256")
    assert c.post("/api/recognize", headers={"Authorization": f"Bearer {bad_iss}"}).status_code == 401


def test_demo_ws_can_be_exposed(monkeypatch):
    c = make_client(monkeypatch, COACH_ENV="production", COACH_API_KEYS="k1", COACH_EXPOSE_DEMO_WS="1")
    with c.websocket_connect("/ws/demo?token=k1&reps=r3b") as ws:
        assert ws.receive_json() == {"query": "reps=r3b"}
        ws.send_text("bye")
    with pytest.raises(Exception):
        with c.websocket_connect("/ws/demo"):
            pass


def test_stream_limit(monkeypatch):
    c = make_client(monkeypatch, COACH_MAX_STREAMS="1")
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert DeployGuard.active_streams == 1
        with pytest.raises(Exception):
            with c.websocket_connect("/ws"):
                pass
        ws.send_text("bye")
    with c.websocket_connect("/ws") as ws:              # slot freed
        ws.receive_json()
        ws.send_text("bye")


def test_describe(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COACH_ENV", "production")
    monkeypatch.setenv("COACH_API_KEYS", "k")
    monkeypatch.setenv("COACH_MAX_STREAMS", "2")
    d = GuardConfig.from_env().describe()
    assert d == {"production": True, "auth": ["api_key"], "max_streams": 2, "demo_ws": False}
