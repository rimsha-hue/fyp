"""Deployment guard for the server: which routes are reachable, who may use them, how many live streams.

Everything is set by environment variables (deploy/coach.env.example). With none of them set, nothing changes:
the local demo stays open on 127.0.0.1 exactly as before.

COACH_ENV=production       only PUBLIC_PATHS (+ /ws/demo with COACH_EXPOSE_DEMO_WS=1) answer; everything else is 404.
                           Refuses to start without a token check unless COACH_ALLOW_NO_AUTH=1.
COACH_API_KEYS             comma-separated static keys (server-to-server, testing).
SUPABASE_JWT_SECRET        Supabase legacy JWT secret (HS256 tokens).
SUPABASE_URL               https://<project>.supabase.co: tokens signed with the project's JWT signing keys
                           (RS256 / ES256, checked against <url>/auth/v1/.well-known/jwks.json).
COACH_MAX_STREAMS          live WebSocket streams at once (0 = no limit). Extra connections get HTTP 503.

A request passes when any configured check accepts its token. The token comes from the header
"Authorization: Bearer <token>" or, for clients that cannot set WebSocket headers, the query "?token=<token>".
The query value is removed before the request reaches the app.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import os
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode

PUBLIC_PATHS = ("/healthz", "/ws", "/api/recognize")      # reachable in production
NO_AUTH_PATHS = ("/healthz",)
STREAM_PATHS = ("/ws", "/ws/demo")
# With COACH_EXPOSE_DEMO_WS=1 the mobile demo also needs these (JWT query token, same as /ws/demo).
DEMO_HTTP_PREFIXES = ("/api/curl_report/", "/api/run_log/")


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class GuardConfig:
    production: bool = False
    api_keys: tuple[str, ...] = ()
    jwt_secret: str = ""
    supabase_url: str = ""
    allow_no_auth: bool = False
    expose_demo_ws: bool = False
    max_streams: int = 0
    allowed: tuple[str, ...] = field(default=())
    protected: tuple[str, ...] = field(default=())

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys or self.jwt_secret or self.supabase_url)

    @classmethod
    def from_env(cls) -> "GuardConfig":
        production = os.environ.get("COACH_ENV", "").strip().lower() == "production"
        expose_demo = _on("COACH_EXPOSE_DEMO_WS")
        allowed = PUBLIC_PATHS + (("/ws/demo",) if expose_demo else ())
        protected = tuple(p for p in allowed if p not in NO_AUTH_PATHS) if production \
            else ("/ws", "/api/recognize")
        c = cls(production=production,
                api_keys=tuple(k.strip() for k in os.environ.get("COACH_API_KEYS", "").split(",") if k.strip()),
                jwt_secret=os.environ.get("SUPABASE_JWT_SECRET", "").strip(),
                supabase_url=os.environ.get("SUPABASE_URL", "").strip().rstrip("/"),
                allow_no_auth=_on("COACH_ALLOW_NO_AUTH"),
                expose_demo_ws=expose_demo,
                max_streams=int(os.environ.get("COACH_MAX_STREAMS", "0") or 0),
                allowed=allowed, protected=protected)
        c.validate()
        return c

    def validate(self) -> None:
        if self.production and not self.auth_enabled and not self.allow_no_auth:
            raise RuntimeError("COACH_ENV=production without a token check: set COACH_API_KEYS, SUPABASE_JWT_SECRET "
                               "or SUPABASE_URL (or COACH_ALLOW_NO_AUTH=1 to run open on purpose)")
        if self.max_streams < 0:
            raise RuntimeError("COACH_MAX_STREAMS must be >= 0")

    def describe(self) -> dict:
        methods = [m for m, on in (("api_key", self.api_keys), ("supabase_hs256", self.jwt_secret),
                                   ("supabase_jwks", self.supabase_url)) if on]
        return {"production": self.production, "auth": methods or None,
                "max_streams": self.max_streams or None, "demo_ws": self.expose_demo_ws or not self.production}


class TokenVerifier:
    def __init__(self, cfg: GuardConfig):
        self.cfg = cfg
        self._jwks = None
        if cfg.jwt_secret or cfg.supabase_url:
            import jwt                                    # PyJWT, only needed when a JWT check is on
            self._jwt = jwt
            if cfg.supabase_url:
                self._jwks = jwt.PyJWKClient(f"{cfg.supabase_url}/auth/v1/.well-known/jwks.json",
                                             cache_keys=True, lifespan=3600)

    def _check_jwt(self, token: str) -> bool:
        jwt = self._jwt
        opts = {"require": ["exp"]}
        if self.cfg.jwt_secret:
            try:
                jwt.decode(token, self.cfg.jwt_secret, algorithms=["HS256"], audience="authenticated",
                           options=opts)
                return True
            except jwt.PyJWTError:
                pass
        if self._jwks is not None:
            try:
                key = self._jwks.get_signing_key_from_jwt(token)
                jwt.decode(token, key.key, algorithms=["RS256", "ES256"], audience="authenticated",
                           issuer=f"{self.cfg.supabase_url}/auth/v1", options=opts)
                return True
            except (jwt.PyJWTError, jwt.PyJWKClientError):
                pass
        return False

    async def check(self, token: str | None) -> bool:
        if not token:
            return False
        if any(hmac.compare_digest(token.encode(), k.encode()) for k in self.cfg.api_keys):
            return True
        if self.cfg.jwt_secret or self._jwks is not None:
            return await asyncio.to_thread(self._check_jwt, token)   # JWKS fetch may hit the network
        return False


def _token_and_clean_query(scope) -> tuple[str | None, bytes]:
    token = None
    for k, v in scope.get("headers", []):
        if k == b"authorization":
            s = v.decode("latin-1").strip()
            if s[:7].lower() == "bearer ":
                token = s[7:].strip()
    pairs = parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
    rest = [(k, v) for k, v in pairs if k != "token"]
    if token is None:
        token = next((v for k, v in pairs if k == "token"), None)
    return token, urlencode(rest).encode("latin-1")


class DeployGuard:
    """Pure ASGI middleware (HTTP and WebSocket)."""

    active_streams = 0

    def __init__(self, app, config: GuardConfig | None = None):
        self.app = app
        self.cfg = config or GuardConfig.from_env()
        self.verifier = TokenVerifier(self.cfg)

    async def _reject(self, scope, receive, send, status: int, detail: str):
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": status, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return
        await receive()                                   # websocket.connect
        if "websocket.http.response" in scope.get("extensions", {}):
            await send({"type": "websocket.http.response.start", "status": status, "headers": headers})
            await send({"type": "websocket.http.response.body", "body": body})
        else:
            await send({"type": "websocket.close", "code": 1008})

    def _demo_http_path(self, path: str) -> bool:
        return self.cfg.expose_demo_ws and path.startswith(DEMO_HTTP_PREFIXES)

    def _path_allowed(self, path: str) -> bool:
        if path in self.cfg.allowed:
            return True
        return self._demo_http_path(path)

    def _path_protected(self, path: str) -> bool:
        if path in self.cfg.protected:
            return True
        return self._demo_http_path(path)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if self.cfg.production and not self._path_allowed(path):
            return await self._reject(scope, receive, send, 404, "Not Found")
        if self._path_protected(path) and (self.cfg.auth_enabled or self.cfg.production):
            token, query = _token_and_clean_query(scope)
            scope = {**scope, "query_string": query}
            if self.cfg.auth_enabled and not await self.verifier.check(token):
                return await self._reject(scope, receive, send, 401, "missing or invalid token")
        if scope["type"] == "websocket" and path in STREAM_PATHS:
            cls = type(self)
            if self.cfg.max_streams and cls.active_streams >= self.cfg.max_streams:
                return await self._reject(scope, receive, send, 503, "server busy: too many live streams")
            cls.active_streams += 1
            try:
                return await self.app(scope, receive, send)
            finally:
                cls.active_streams -= 1
        return await self.app(scope, receive, send)
