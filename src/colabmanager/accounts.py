"""One Google user per alias, without modifying the Colab CLI's default login."""

import getpass
import json
import sys
import webbrowser
from importlib.resources import files
from pathlib import Path

import keyring
from colab_cli.auth import REMOTE_REDIRECT_URI
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from .local import Problem, identifier, root, write_json

SERVICE = "ColabManager"
COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
SCOPES = ["openid", "https://www.googleapis.com/auth/userinfo.email", COLAB_SCOPE]
USERINFO = "https://openidconnect.googleapis.com/v1/userinfo"


def profile(alias: str) -> Path:
    return root() / "accounts" / f"{identifier(alias)}.json"


def aliases() -> list[str]:
    return sorted(p.stem for p in (root() / "accounts").glob("*.json"))


def authorize() -> Credentials:
    """Use the official CLI's installed client and remote redirect in a local TTY."""
    if not sys.stdin.isatty():
        raise Problem("tty_required", "Open a local terminal to sign in.")
    config = json.loads(files("colab_cli").joinpath("oauth_config.json").read_text())
    flow = InstalledAppFlow.from_client_config(config, SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    url, _ = flow.authorization_url(prompt="consent select_account", token_usage="remote")
    print("Complete Google authorization in your browser. Fallback URL:", file=sys.stderr)
    print(url, file=sys.stderr)
    webbrowser.open(url)
    code = getpass.getpass("Paste the Google authorization code here (hidden): ").strip()
    # Partial consent can return a different set of scopes. Inspect the actual grant.
    flow.oauth2session.scope = None
    grant = flow.fetch_token(code=code)
    flow.oauth2session.scope = grant.get("scope")
    credentials = flow.credentials
    if not credentials.refresh_token or not credentials.has_scopes([COLAB_SCOPE]):
        raise Problem("missing_scope", "Grant Colab access and offline refresh to continue.")
    return credentials


def register(alias: str, credentials: Credentials, *, renew: bool = False) -> None:
    path = profile(alias)
    if path.exists() and not renew:
        raise Problem("alias_taken", f"Account {alias} already exists.")
    with AuthorizedSession(credentials) as session:
        response = session.get(USERINFO, timeout=20)
        response.raise_for_status()
        subject = response.json()["sub"]
    for name in aliases():
        same_user = json.loads(profile(name).read_text())["subject"] == subject
        if name == alias and not same_user:
            raise Problem("wrong_user", f"Sign in to the original Google account for {alias}.")
        if name != alias and same_user:
            raise Problem("duplicate_account", f"This Google account is registered as {name}.")
    keyring.set_password(SERVICE, alias, credentials.to_json())
    write_json(path, {"subject": subject})


def connect(alias: str) -> AuthorizedSession:
    """Background calls never fall back to interactive authorization."""
    if not profile(alias).exists():
        raise Problem("unknown_account", f"Register {alias} with colabmgr account add.")
    raw = keyring.get_password(SERVICE, alias)
    if not raw:
        raise Problem("reauth_required", f"Run colabmgr account login {alias}.")
    credentials = Credentials.from_authorized_user_info(json.loads(raw))
    if not credentials.valid:
        credentials.refresh(Request())
        keyring.set_password(SERVICE, alias, credentials.to_json())
    return AuthorizedSession(credentials)


def forget(alias: str) -> None:
    """Remove only this application's local login."""
    path = profile(alias)
    if not path.exists():
        raise Problem("unknown_account", f"No registered account named {alias}.")
    if keyring.get_password(SERVICE, alias) is not None:
        keyring.delete_password(SERVICE, alias)
    path.unlink()
