"""End-to-end API tests against a tiny model trained on synthetic data."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

TX = {"timestamp": "2022-09-09 10:15:00", "from_bank": 1, "from_account": "0000000A",
      "to_bank": 2, "to_account": "0000000B", "amount_received": 5000.0,
      "receiving_currency": "US Dollar", "amount_paid": 5000.0,
      "payment_currency": "US Dollar", "payment_format": "ACH"}


@pytest.fixture(scope="module")
def client(synth_db, trained_model):
    mp = pytest.MonkeyPatch()
    mp.setenv("AML_DB", synth_db)
    mp.setenv("AML_MODEL_DIR", trained_model)
    from api.main import app
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model"]


def test_score_returns_one_result_per_transaction_in_order(client):
    batch = [dict(TX, amount_paid=a, amount_received=a) for a in (100.0, 5000.0, 20000.0)]
    r = client.post("/score", json={"transactions": batch})
    assert r.status_code == 200
    body = r.json()
    assert [x["index"] for x in body["results"]] == [0, 1, 2]
    for x in body["results"]:
        assert 0.0 <= x["probability"] <= 1.0
        assert x["flagged"] == (x["probability"] >= body["threshold"])


def test_explanations_are_top5_sorted_by_impact(client):
    res = client.post("/score", json={"transactions": [TX]}).json()["results"][0]
    contribs = [abs(f["contribution"]) for f in res["top_features"]]
    assert len(contribs) == 5
    assert contribs == sorted(contribs, reverse=True)


def test_unknown_category_is_handled(client):
    r = client.post("/score", json={"transactions": [dict(TX, payment_currency="Space Credits")]})
    assert r.status_code == 200


def test_new_accounts_with_no_history_are_handled(client):
    tx = dict(TX, from_account="NEW00001", to_account="NEW00002")
    res = client.post("/score", json={"transactions": [tx]}).json()["results"][0]
    assert np.isfinite(res["probability"])


@pytest.mark.parametrize("payload", [
    {"transactions": []},                                              # empty batch
    {"transactions": [dict(TX, amount_paid=-5)]},                      # negative amount
    {"transactions": [{k: v for k, v in TX.items() if k != "to_bank"}]},  # missing field
    {"transactions": [dict(TX, timestamp="not a date")]},             # bad timestamp
])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/score", json=payload).status_code == 422
