"""Authentication Client for SYNA SmartHome OS backend_hesta.

Supports:
1. Direct static Bearer token (via SYNA_BACKEND_TOKEN)
2. Login flow via POST /api/v1/auth/login if credentials (email/password) are provided
3. Graceful handling if no auth configured (e.g. permitAll or test mode)
"""

from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger("perception.auth")


class AuthError(RuntimeError):
    pass


class AuthClient:
    def __init__(
        self,
        base_url: str,
        token: str = "",
        email: str = "",
        password: str = "",
        session: requests.Session | None = None,
    ):
        self._base = base_url.rstrip("/")
        self._token = token.strip()
        self._email = email.strip()
        self._password = password.strip()
        self._http = session or requests.Session()
        self._access_token: str | None = self._token if self._token else None
        self._refresh_token: str | None = None
        self._expires_at: float = time.time() + 86400 if self._token else 0.0

    @property
    def has_credentials(self) -> bool:
        return bool(self._token or (self._email and self._password))

    def get_access_token(self) -> str | None:
        """Return a valid access token or None if no auth credentials are configured."""
        if not self.has_credentials:
            return None

        # Return static token if provided
        if self._token:
            return self._token

        # Check existing token expiration
        if self._access_token and time.time() < self._expires_at - 30:
            return self._access_token

        # Refresh or login
        if self._refresh_token:
            try:
                return self._refresh()
            except AuthError:
                log.info("Token refresh failed; re-authenticating with login credentials")

        return self.login()

    def login(self) -> str:
        """Login to backend_hesta via POST /api/v1/auth/login."""
        if not self._email or not self._password:
            raise AuthError("No authentication token or credentials provided.")

        data = self._post("/api/v1/auth/login", {"email": self._email, "password": self._password})
        return self._store(data)

    def invalidate(self) -> None:
        """Invalidate the cached access token upon receiving HTTP 401."""
        if not self._token:
            self._access_token = None

    def _refresh(self) -> str:
        data = self._post("/api/v1/auth/refresh", {"refreshToken": self._refresh_token})
        return self._store(data)

    def _store(self, data: dict) -> str:
        token = data.get("accessToken")
        if not token:
            raise AuthError("Malformed auth response: 'accessToken' field missing.")
        self._access_token = token
        self._refresh_token = data.get("refreshToken")
        self._expires_at = time.time() + float(data.get("expiresIn", 3600))
        user = data.get("user") or {}
        log.info("Authenticated successfully as %s", user.get("email") or "user")
        return self._access_token

    def _post(self, path: str, body: dict) -> dict:
        url = f"{self._base}{path}"
        try:
            resp = self._http.post(url, json=body, timeout=8)
        except requests.Timeout as exc:
            raise AuthError(f"Backend authentication timed out at {url}") from exc
        except requests.RequestException as exc:
            raise AuthError(f"Cannot reach backend at {url}: {exc}") from exc

        if resp.status_code == 401:
            raise AuthError("Authentication failed: invalid credentials (HTTP 401).")
        if resp.status_code >= 400:
            raise AuthError(f"Auth request failed: HTTP {resp.status_code}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise AuthError("Non-JSON response from authentication endpoint") from exc

        # backend_hesta ApiResponse<AuthResponse> structure: { code: 1000, message: ..., result: { ... } }
        # or legacy { success: true, data: { ... } }
        data = payload.get("result") or payload.get("data")
        if not isinstance(data, dict):
            code = payload.get("code")
            msg = payload.get("message")
            raise AuthError(f"Authentication rejected by backend (code={code}, message={msg})")
        return data
