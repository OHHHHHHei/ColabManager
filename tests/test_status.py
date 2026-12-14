from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest

from colabmanager import status
from colabmanager.colab import Colab, Usage
from colabmanager.local import Problem


def test_adapter_keeps_eligibility_without_extra_requests() -> None:
    response = {
        "currentBalance": 9,
        "consumptionRateHourly": 6,
        "assignmentsCount": 1,
        "eligibleGpus": ["T4"],
        "ineligibleGpus": ["H100"],
        "ignored": "private",
    }
    with patch("colabmanager.colab.connect") as connect:
        request = connect.return_value.request
        import json

        request.return_value.text = json.dumps(response)
        usage = Colab("a").usage()
        request.assert_called_once()
    assert usage.eligible_gpus == ["T4"]
    assert usage.minutes() == 90
    assert usage.minutes(1) == 80
    assert "private" not in usage.model_dump_json()


def test_partial_snapshot_keeps_other_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(alias: str) -> MagicMock:
        if alias == "locked":
            raise Problem("reauth_required", "expired")
        api = MagicMock()
        api.usage.return_value = Usage(
            balance_cu=100, cu_per_hour=0, assignments=0, eligible_gpus=[]
        )
        if alias == "offline":
            api.instances.side_effect = OSError()
        else:
            api.instances.return_value = {}
        return api

    monkeypatch.setattr(status, "Colab", fake)
    monkeypatch.setattr(status, "aliases", lambda: ["locked", "offline", "active"])
    result = status.overview(Namespace(account=None, with_lab=False))
    assert not result["ok"]
    a, b, c = result["accounts"]
    assert a["errors"]["auth"] == "reauth_required"
    assert b["instances"] is None
    assert b["usage"]["balance_cu"] == 100
    assert c["instances"] == []
    assert c["budget_minutes"] is None
