import json
from unittest.mock import patch

import pytest

from contracts import DelegationRequest, RoutingConstraints
from gateway import Gateway, Settings, safe_call
from providers.compatible import CompatibleProvider
from routing import Router

LOCAL = "http://127.0.0.1:11434/v1"


def test_local_is_explicit_and_requires_no_discovery():
    with patch("http.client.HTTPConnection") as connect:
        client = connect.return_value
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
        provider = CompatibleProvider(LOCAL, "sample", trust_local=True)
        router = Router({provider.name: provider})
        local = RoutingConstraints(privacy_mode="local_only")
        assert router.inspect(DelegationRequest("example", constraints=local)) == {"compatible": []}
        connect.assert_not_called()
        assert provider.delegate("한글 🧭", 32, 4) == "ok"
        connect.assert_called_once_with("127.0.0.1", 11434, timeout=4)
        method, path, body, headers = client.request.call_args.args
        assert (method, path) == ("POST", "/v1/chat/completions")
        assert "Authorization" not in headers
        assert json.loads(body) == {
            "messages": [{"role": "user", "content": "한글 🧭"}],
            "stream": False,
            "model": "sample",
            "max_tokens": 32,
        }
        client.close.assert_called_once()


def test_loopback_is_not_automatically_trusted_or_used_for_extraction():
    provider = CompatibleProvider(LOCAL, "sample")
    request = DelegationRequest(
        "example", constraints=RoutingConstraints(privacy_mode="local_only", require_evidence=True)
    )
    reasons = Router({provider.name: provider}).inspect(request)["compatible"]
    assert "external_provider_forbidden" in reasons
    assert len(reasons) == 2
    with pytest.raises(NotImplementedError):
        provider.extract_findings("example", {}, 32, 4)


@pytest.mark.parametrize(
    "bad",
    [
        "http://example.org/v1",
        "https://user@localhost",
        "https://example.org?query",
        "https://example.org:bad",
        "https://example.org/v1/chat/completions",
        "",
    ],
)
def test_reject_invalid_endpoint(bad):
    with pytest.raises(ValueError):
        CompatibleProvider(bad, "sample")


def test_remote_requires_explicit_external_routing():
    with pytest.raises(ValueError):
        CompatibleProvider("https://example.org", "sample", trust_local=True)
    with pytest.raises(ValueError):
        CompatibleProvider(LOCAL, " ")


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (307, "MODEL_PROVIDER_ERROR"),
        (401, "MODEL_PROVIDER_ERROR"),
        (429, "MODEL_TEMPORARILY_UNAVAILABLE"),
        (503, "MODEL_TEMPORARILY_UNAVAILABLE"),
        (200, "MODEL_RESPONSE_INVALID"),
    ],
)
def test_no_redirect_retry_or_payload_in_errors(status, code):
    with patch("http.client.HTTPSConnection") as connect:
        client = connect.return_value
        reply = client.getresponse.return_value
        reply.status = status
        reply.read.return_value = b"private body"
        provider = CompatibleProvider("https://example.org/team/v1/", "a/b", api_key="example")
        result = safe_call(lambda: Gateway(provider, Settings()).delegate("test"))
        assert result["error_code"] == code
        assert "private" not in str(result)
        assert "example" not in repr(provider)
        assert client.request.call_count == 1
        assert client.request.call_args.args[1] == "/team/v1/chat/completions"
        assert client.request.call_args.args[3]["Authorization"] == "Bearer example"


def test_timeout_has_a_sanitized_retryable_result():
    with patch("http.client.HTTPConnection") as connect:
        client = connect.return_value
        client.request.side_effect = TimeoutError("private body")
        gateway = Gateway(CompatibleProvider(LOCAL, "sample"), Settings())
        result = safe_call(lambda: gateway.delegate("test"))
        assert result["error_code"] == "MODEL_TEMPORARILY_UNAVAILABLE"
        assert "private" not in str(result)
        assert client.request.call_count == 1


@pytest.mark.parametrize("limit", [0, -1, float("inf")])
def test_invalid_timeout_makes_no_request(limit):
    with patch("http.client.HTTPConnection") as connect, pytest.raises(ValueError):
        CompatibleProvider(LOCAL, "sample").delegate("test", 64, limit)
    connect.assert_not_called()
