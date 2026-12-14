"""No real Google, OS keyring or default CLI profile in these tests."""

import json
from unittest.mock import MagicMock, patch

import pytest
from google.auth.exceptions import RefreshError

from colabmanager import accounts
from colabmanager.local import Problem, problem


def test_register_keeps_existing_identity_on_login_error() -> None:
    credentials = MagicMock()
    credentials.to_json.return_value = "dummy"
    with (
        patch.object(accounts, "AuthorizedSession") as session,
        patch.object(accounts.keyring, "set_password") as save,
    ):
        info = session.return_value.__enter__.return_value.get.return_value
        info.json.return_value = {"sub": "first"}
        accounts.register("one", credentials)
        with pytest.raises(Problem, match="registered as one"):
            accounts.register("two", credentials)
        info.json.return_value = {"sub": "second"}
        with pytest.raises(Problem, match="original Google account"):
            accounts.register("one", credentials, renew=True)
        save.assert_called_once_with("ColabManager", "one", "dummy")


def test_refresh_only_updates_the_selected_alias() -> None:
    accounts.write_json(accounts.profile("one"), {"subject": "first"})
    with patch.object(accounts, "keyring") as store, patch.object(accounts, "Credentials") as creds:
        store.get_password.return_value = json.dumps({"token": "fixture"})
        saved = creds.from_authorized_user_info.return_value
        saved.valid = False
        saved.to_json.return_value = "new"
        accounts.connect("one").close()
        saved.refresh.assert_called_once()
        store.get_password.assert_called_once_with("ColabManager", "one")
        store.set_password.assert_called_once_with("ColabManager", "one", "new")


def test_missing_login_is_noninteractive() -> None:
    with pytest.raises(Problem, match="Register"):
        accounts.connect("unregistered")
    accounts.write_json(accounts.profile("one"), {"subject": "first"})
    with patch.object(accounts.keyring, "get_password", return_value=None), pytest.raises(Problem):
        accounts.connect("one")
    assert problem(RefreshError("invalid_grant")).code == "reauth_required"
    assert problem(RefreshError("timeout")).code == "refresh_failed"
    assert "private" not in str(problem(RuntimeError("private")))


@pytest.mark.parametrize("bad", ["../oops", "a/b", "", ".", "--help"])
def test_invalid_alias(bad: str) -> None:
    with pytest.raises(Problem):
        accounts.profile(bad)
