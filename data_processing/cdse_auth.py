import os
import time

import requests
from dotenv import load_dotenv

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)


class CDSEAuth:
    """Handles Copernicus Data Space OAuth token lifecycle."""

    def __init__(self, username=None, password=None):
        load_dotenv()
        self.username = username or os.getenv("CDSE_USERNAME")
        self.password = password or os.getenv("CDSE_PASSWORD")
        self._access_token = None
        self._refresh_token = None
        self._expires_at = 0

        if not self.username or not self.password:
            raise ValueError(
                "CDSE credentials missing. Copy .env.example to .env and set "
                "CDSE_USERNAME and CDSE_PASSWORD."
            )

    def _request_token(self, data):
        response = requests.post(TOKEN_URL, data=data, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(
                f"CDSE authentication failed ({response.status_code}): "
                f"{response.text}"
            )
        payload = response.json()
        self._access_token = payload["access_token"]
        self._refresh_token = payload.get("refresh_token")
        self._expires_at = time.time() + payload.get("expires_in", 600) - 30

    def login(self):
        self._request_token(
            {
                "client_id": "cdse-public",
                "username": self.username,
                "password": self.password,
                "grant_type": "password",
            }
        )
        return self._access_token

    def refresh(self):
        if not self._refresh_token:
            return self.login()
        self._request_token(
            {
                "client_id": "cdse-public",
                "grant_type": "refresh_token",
                "refresh_token": self._refresh_token,
            }
        )
        return self._access_token

    def get_token(self):
        if not self._access_token or time.time() >= self._expires_at:
            if self._refresh_token:
                try:
                    return self.refresh()
                except RuntimeError:
                    pass
            return self.login()
        return self._access_token

    def auth_header(self):
        return f"Authorization: Bearer {self.get_token()}"
