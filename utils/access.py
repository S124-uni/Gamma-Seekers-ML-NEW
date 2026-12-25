"""Google OIDC authorization policy shared by all administrator routes and actions."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
import re
from time import time
from urllib.parse import urlsplit

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


GOOGLE_PROVIDER = "google"
GOOGLE_METADATA_URL = "https://accounts.google.com/.well-known/openid-configuration"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+", flags=re.ASCII)
_GOOGLE_CLIENT_ID = re.compile(r"[A-Za-z0-9-]+\.apps\.googleusercontent\.com")


@dataclass(frozen=True)
class GoogleAdminSettings:
    client_id: str
    emails: frozenset[str]


def _normalize_email(value) -> str | None:
    if not isinstance(value, str):
        return None
    email = value.strip().lower()
    return email if len(email) <= 254 and _EMAIL_PATTERN.fullmatch(email) else None


def _valid_callback(value) -> bool:
    if not isinstance(value, str):
        return False
    if value == "http://localhost:8555/oauth2callback":
        return True
    try:
        callback = urlsplit(value)
        return (
            callback.scheme == "https"
            and callback.hostname is not None
            and callback.username is None and callback.password is None
            and callback.port in (None, 443)
            and callback.path == "/oauth2callback"
            and not callback.query and not callback.fragment
        )
    except ValueError:
        return False


def admin_settings() -> GoogleAdminSettings | None:
    """Require the named Google provider and an explicit, non-empty email allowlist."""
    try:
        auth = st.secrets["auth"]
        admin = st.secrets["gamma_admin"]
    except (KeyError, StreamlitSecretNotFoundError):
        return None
    if not isinstance(auth, Mapping) or not isinstance(admin, Mapping):
        return None
    provider = auth.get(GOOGLE_PROVIDER)
    if not isinstance(provider, Mapping) or provider.get("server_metadata_url") != GOOGLE_METADATA_URL:
        return None
    client_id, client_secret = provider.get("client_id"), provider.get("client_secret")
    cookie_secret = auth.get("cookie_secret")
    if (
        not isinstance(client_id, str) or not _GOOGLE_CLIENT_ID.fullmatch(client_id)
        or not isinstance(client_secret, str) or not client_secret.strip()
        or not isinstance(cookie_secret, str) or len(cookie_secret.strip()) < 32
        or not _valid_callback(auth.get("redirect_uri"))
        or auth.get("expose_tokens")
    ):
        return None
    allowlist = admin.get("emails")
    if not isinstance(allowlist, (list, tuple)) or not allowlist:
        return None
    emails = [_normalize_email(address) for address in allowlist]
    if None in emails:
        return None
    return GoogleAdminSettings(client_id=client_id, emails=frozenset(emails))


def admin_email() -> str | None:
    """Authorize only a current, verified Google identity issued to this OAuth client."""
    settings = admin_settings()
    if settings is None or not st.user.is_logged_in:
        return None
    user = st.user
    email, subject = _normalize_email(user.get("email")), user.get("sub")
    expiry = user.get("exp")
    if (
        user.get("iss") not in GOOGLE_ISSUERS
        or user.get("aud") != settings.client_id
        or user.get("azp", settings.client_id) != settings.client_id
        or not isinstance(subject, str) or not subject.strip()
        or user.get("email_verified") is not True
        or email not in settings.emails
        or type(expiry) not in (int, float)
        or not isfinite(expiry) or expiry <= time()
    ):
        return None
    return email


def is_admin() -> bool:
    return admin_email() is not None


def require_admin() -> None:
    """Enforce authorization before accessing private data or running an admin action."""
    if not is_admin():
        raise PermissionError("Administrator access is required.")
