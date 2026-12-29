# reprise et etat memorise du client Valhalla
from unittest.mock import MagicMock, patch

import httpx
import pytest

from alpineroute.config import VALHALLA_RETRY_DELAYS_S
from alpineroute.routing import valhalla_client as vc

OK = MagicMock(status_code=200)
CUT = httpx.ConnectError("refused")


def _post(*effects):
    return patch.object(vc.httpx, "post", side_effect=list(effects))


def test_budget_covers_10s():
    assert 10 < sum(VALHALLA_RETRY_DELAYS_S) < 30


def test_cut_then_back():
    with _post(CUT, MagicMock(status_code=503), OK) as p:
        assert vc.post("/route", {}) is OK
    assert p.call_count == 3


@pytest.mark.parametrize("code", [400, 500])
def test_no_retry_on_answer(code):
    with _post(MagicMock(status_code=code)) as p:
        assert vc.post("/route", {}).status_code == code
    assert p.call_count == 1


def test_no_retry_on_slow_answer():
    with _post(httpx.ReadTimeout("lent")) as p, pytest.raises(httpx.ReadTimeout):
        vc.post("/route", {})
    assert p.call_count == 1


def test_long_cut_waits_once():
    n = len(VALHALLA_RETRY_DELAYS_S) + 1
    with patch.object(vc.httpx, "post", side_effect=CUT) as p:
        for _ in range(2):
            with pytest.raises(httpx.ConnectError):
                vc.post("/route", {})
    assert p.call_count == n + 1   # le 2e appel sait deja que c'est coupe


def test_state_kept_30s():
    with patch.object(vc.httpx, "get", return_value=OK) as g, patch.object(vc.time, "monotonic") as t:
        t.return_value = 100.0
        assert vc.available() and vc.available()
        assert g.call_count == 1
        t.return_value = 131.0
        assert vc.available() and g.call_count == 2


def test_never_seen_up_no_wait():
    with patch.object(vc.httpx, "get", side_effect=CUT) as g:
        assert vc.available() is False
    assert g.call_count == 1


def test_status_retried_if_was_up():
    with patch.object(vc.httpx, "get", side_effect=[OK, CUT, OK]) as g, \
         patch.object(vc.time, "monotonic") as t:
        t.return_value = 100.0
        vc.available()
        t.return_value = 200.0
        assert vc.available() is True
    assert g.call_count == 3


def test_network_exit_asked_once():
    # une seule recherche de sortie reseau par calcul
    from alpineroute.stages import network_plan
    ctx = MagicMock(start=(45.9, 6.9), end=(45.8, 6.9), max_diff=4)
    leg = {"exit_point": (45.85, 6.9), "approach": {}, "snap_m": 10}
    with patch.object(network_plan, "find_network_exit", return_value=leg) as ex, \
         patch.object(network_plan, "find_network_entry") as en:
        assert network_plan._hybrid_leg(ctx).kind == "exit"
    assert ex.call_count == 1 and en.call_count == 0
