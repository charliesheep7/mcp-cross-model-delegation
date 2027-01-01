"""Opt-in text delegation to a single Chat Completions endpoint."""

import http.client
import json
import math
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from contracts import ProviderCapabilities


class EndpointError(RuntimeError):
    def __init__(self, status: int):
        self.status_code = status
        super().__init__(f"Chat Completions returned HTTP {status}")


@dataclass(frozen=True)
class CompatibleProvider:
    """Direct Python use only. A loopback listener can itself be a cloud relay."""

    name = "compatible"
    base_url: str = field(repr=False)
    model: str
    api_key: str | None = field(default=None, repr=False, kw_only=True)
    trust_local: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("Provide a model ID")
        if self.api_key is not None and not (
            self.api_key.isascii()
            and self.api_key.isprintable()
            and self.api_key.strip()
            and " " not in self.api_key
        ):
            raise ValueError("Provide a valid key or omit it")
        try:
            url = urlsplit(self.base_url)
            host, port = url.hostname, url.port
        except ValueError:
            raise ValueError("Invalid API root") from None
        loopback = host in {"127.0.0.1", "::1", "localhost"}
        if (
            not host
            or port == 0
            or url.username is not None
            or url.scheme not in ({"http", "https"} if loopback else {"https"})
            or not self.base_url.isascii()
            or any(not 32 < ord(c) < 127 or c in "?#\\" for c in self.base_url)
            or url.path.rstrip("/").endswith("/chat/completions")
        ):
            raise ValueError("Use an HTTPS API root or a loopback HTTP server")
        if type(self.trust_local) is not bool or (self.trust_local and not loopback):
            raise ValueError("Only a verified loopback deployment can be marked local")

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(external_provider=not self.trust_local)

    def delegate(self, prompt: str, max_output_tokens: int, timeout_seconds: float) -> str:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or max_output_tokens <= 0:
            raise ValueError("Use positive output and timeout limits")
        url = urlsplit(self.base_url)
        secure = url.scheme == "https"
        connect = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        conn = connect(url.hostname, url.port or (443 if secure else 80), timeout=timeout_seconds)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_output_tokens,
                "stream": False,
            }
        ).encode()
        try:
            conn.request("POST", url.path.rstrip("/") + "/chat/completions", body, headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise EndpointError(response.status)
            try:
                choice = json.loads(response.read())["choices"][0]
                message = choice["message"]
                if choice.get("finish_reason") not in (None, "stop"):
                    return ""
                if message.get("role", "assistant") != "assistant":
                    return ""
                text = message["content"]
                return text if isinstance(text, str) else ""
            except (ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError):
                # Gateway maps empty output to MODEL_RESPONSE_INVALID.
                return ""
        except TimeoutError:
            raise TimeoutError("Chat Completions timed out") from None
        except (OSError, http.client.HTTPException):
            raise ConnectionError("Chat Completions connection failed") from None
        finally:
            conn.close()

    def extract_findings(
        self, prompt: str, schema: dict, max_output_tokens: int, timeout_seconds: float
    ) -> str:
        raise NotImplementedError("Structured extraction is unavailable")
