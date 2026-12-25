import pytest

from app.runtime.tool_ledger import fingerprint_request


def test_request_fingerprint_is_deterministic_for_equivalent_json():
    assert fingerprint_request({"b": 2, "a": 1}) == fingerprint_request({"a": 1, "b": 2})


def test_request_fingerprint_rejects_non_json_and_non_object_payloads():
    with pytest.raises(ValueError, match="JSON object"):
        fingerprint_request(["not", "an", "object"])

    with pytest.raises(ValueError, match="valid JSON"):
        fingerprint_request({"not_json": float("nan")})
