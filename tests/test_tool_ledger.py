import pytest

from app.runtime.tool_ledger import _validate_persisted_payload, fingerprint_request


def test_request_fingerprint_is_deterministic_for_equivalent_json():
    assert fingerprint_request({"b": 2, "a": 1}) == fingerprint_request({"a": 1, "b": 2})


def test_request_fingerprint_rejects_non_json_and_non_object_payloads():
    with pytest.raises(ValueError, match="JSON object"):
        fingerprint_request(["not", "an", "object"])

    with pytest.raises(ValueError, match="valid JSON"):
        fingerprint_request({"not_json": float("nan")})



def test_tool_ledger_rejects_credentials_and_oversized_result_payloads():
    with pytest.raises(ValueError, match="credential fields"):
        _validate_persisted_payload("result", {"api_key": "should-not-be-stored"})

    with pytest.raises(ValueError, match="credential-like"):
        _validate_persisted_payload(
            "result",
            {"message": "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"},
        )

    with pytest.raises(ValueError, match="1 MiB"):
        _validate_persisted_payload("result", {"large": "x" * 1_048_577})


def test_tool_ledger_allows_redacted_result_and_non_secret_reference():
    _validate_persisted_payload(
        "result",
        {
            "ticket": {"key": "OPS-123"},
            "credential_ref": "vault://agenthub/connector/jira",
            "authorization_status": "not_requested",
        },
    )
