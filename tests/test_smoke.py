"""v0 smoke tests — no network. Validates schemas, config parse, canonical-json parity."""
import os
from pathlib import Path

from vis_schemas import (
    AdvisoryResponse, AskAllResult, ModelConfig, canonical_json, sha256_hex,
)


def test_schemas_roundtrip():
    r = AdvisoryResponse(model_id="opus", ok=True, content="hi", latency_ms=12)
    assert AdvisoryResponse.model_validate_json(r.model_dump_json()) == r
    res = AskAllResult(question="q", responses=[r])
    assert res.responses[0].ok


def test_canonical_json_parity():
    # sorted keys, compact separators, ensure_ascii=False, null kept (not dropped)
    cj = canonical_json({"b": 1, "a": None, "z": "č"})
    assert cj == '{"a":null,"b":1,"z":"č"}'
    assert len(sha256_hex(cj)) == 64


def test_config_parses():
    import yaml
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    assert "models" in raw and len(raw["models"]) >= 1
    # model entries validate as ModelConfig shape (env not interpolated here)
    by_id = {}
    for m in raw["models"]:
        cfg = ModelConfig.model_validate(m)
        assert cfg.provider not in ("openrouter", "anthropic")
        by_id[cfg.id] = cfg
    assert by_id["staff"].provider == "openai_compat"
    assert by_id["staff"].base_url == "${VIS_STAFF_BASE_URL}"
    assert by_id["staff"].family == "custom-staff"
    assert by_id["challenger"].provider == "openai_compat"
    assert by_id["challenger"].base_url == "${VIS_RED_BASE_URL}"
    assert by_id["challenger"].api_key == "${VIS_RED_API_KEY}"
    assert by_id["challenger"].model_id == "${VIS_RED_MODEL_ID}"
    assert by_id["challenger"].family == "custom-red-challenger"
    assert by_id["skeptic"].provider == "openai_compat"
    assert by_id["skeptic"].base_url == "${VIS_RED2_BASE_URL}"
    assert by_id["skeptic"].api_key == "${VIS_RED2_API_KEY}"
    assert by_id["skeptic"].model_id == "${VIS_RED2_MODEL_ID}"
    assert by_id["skeptic"].family == "custom-red-skeptic"
    assert len({by_id["staff"].family, by_id["challenger"].family, by_id["skeptic"].family}) == 3
    assert by_id["neon"].provider == "google"
    assert by_id["neon"].model_id == "gemini-4-neon"
    assert by_id["hydrogen"].provider == "google"
    assert by_id["hydrogen"].model_id == "gemini-4-hydrogen"
    assert raw["defaults"]["staff_model"] == "staff"
    assert raw["defaults"]["red_team"] == ["neon", "hydrogen"]


def test_openai_compat_model_config_validator():
    import pytest
    from pydantic import ValidationError

    # Missing base_url
    with pytest.raises(ValidationError, match="base_url"):
        ModelConfig(id="staff", name="Custom Staff", provider="openai_compat",
                    model_id="${VIS_STAFF_MODEL_ID}", family="custom-staff")
    # Missing family
    with pytest.raises(ValidationError, match="concrete family"):
        ModelConfig(id="staff", name="Custom Staff", provider="openai_compat",
                    base_url="${VIS_STAFF_BASE_URL}", model_id="${VIS_STAFF_MODEL_ID}")
    # Template family refused
    with pytest.raises(ValidationError, match="concrete family"):
        ModelConfig(id="staff", name="Custom Staff", provider="openai_compat",
                    base_url="${VIS_STAFF_BASE_URL}", model_id="${VIS_STAFF_MODEL_ID}",
                    family="${VIS_STAFF_FAMILY}")


def test_openai_compat_provider_ask_and_fail_closed(monkeypatch):
    import asyncio
    import json
    import httpx
    import pytest
    import server

    staff = ModelConfig(
        id="staff",
        name="Custom Staff Model",
        provider="openai_compat",
        base_url="${VIS_STAFF_BASE_URL}",
        api_key="${VIS_STAFF_API_KEY}",
        model_id="${VIS_STAFF_MODEL_ID}",
        family="custom-staff",
        temperature=0.3,
        timeout=45,
    )

    # Missing model_id / base_url / api_key all fail closed
    for var in ("VIS_STAFF_MODEL_ID", "VIS_STAFF_BASE_URL", "VIS_STAFF_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="VIS_STAFF_MODEL_ID"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    monkeypatch.setenv("VIS_STAFF_MODEL_ID", "custom-model-v1")
    with pytest.raises(RuntimeError, match="VIS_STAFF_BASE_URL"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    monkeypatch.setenv("VIS_STAFF_BASE_URL", "   ")
    with pytest.raises(RuntimeError, match="VIS_STAFF_BASE_URL"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    monkeypatch.setenv("VIS_STAFF_BASE_URL", "file:///etc/passwd")
    with pytest.raises(RuntimeError, match="http:// or https://"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    monkeypatch.setenv("VIS_STAFF_BASE_URL", "http://127.0.0.1:8080/v1/")
    with pytest.raises(RuntimeError, match="VIS_STAFF_API_KEY"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    monkeypatch.setenv("VIS_STAFF_API_KEY", "  ")
    with pytest.raises(RuntimeError, match="VIS_STAFF_API_KEY"):
        asyncio.run(server.client.ask(staff, "sys", "hi"))

    # Valid env vars: URL normalizes /v1/ -> /v1/chat/completions
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "STAFF_OK"}}]})

    monkeypatch.setenv("VIS_STAFF_API_KEY", "local")

    async def run_ask():
        c = server.AdvisoryClient()
        await c.http.aclose()
        c.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await c.ask(staff, "sys", "hi")
        finally:
            await c.close()

    assert asyncio.run(run_ask()) == "STAFF_OK"
    assert seen["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert seen["auth"] == "Bearer local"
    assert seen["body"]["model"] == "custom-model-v1"
    assert "chat_template_kwargs" not in seen["body"]

    # extra_body fields are merged into the request (e.g. reasoning switched off)
    plain, staff = staff, staff.model_copy(update={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
    assert asyncio.run(run_ask()) == "STAFF_OK"
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    staff = plain

    # Full /chat/completions URL is preserved without duplication
    monkeypatch.setenv("VIS_STAFF_BASE_URL", "https://example.test/v1/chat/completions")
    assert asyncio.run(run_ask()) == "STAFF_OK"
    assert seen["url"] == "https://example.test/v1/chat/completions"


def test_google_provider_ask_and_fail_closed(monkeypatch):
    import asyncio
    import json
    import httpx
    import pytest
    import server

    neon = ModelConfig(
        id="neon",
        name="Gemini 4 Neon",
        provider="google",
        model_id="gemini-4-neon",
        family="google-neon",
        temperature=0.3,
        timeout=45,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        asyncio.run(server.client.ask(neon, "sys", "hi"))

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setenv("GEMINI_API_KEY", "test-google-key")

    async def run_ask():
        c = server.AdvisoryClient()
        await c.http.aclose()
        c.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await c.ask(neon, "sys", "hi")
        finally:
            await c.close()

    reply = asyncio.run(run_ask())
    assert reply == "OK"
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert seen["auth"] == "Bearer test-google-key"
    assert seen["body"]["model"] == "gemini-4-neon"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_sovereign_red_team_slots_fail_closed_and_dispatch(monkeypatch):
    import asyncio
    import json
    import httpx
    import pytest
    import server

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for var in (
        "VIS_RED_BASE_URL", "VIS_RED_API_KEY", "VIS_RED_MODEL_ID",
        "VIS_RED2_BASE_URL", "VIS_RED2_API_KEY", "VIS_RED2_MODEL_ID",
    ):
        monkeypatch.delenv(var, raising=False)

    challenger = server._model("challenger")
    skeptic = server._model("skeptic")
    assert challenger.family == "custom-red-challenger"
    assert skeptic.family == "custom-red-skeptic"
    assert challenger.family != server._model("staff").family
    assert skeptic.family != server._model("staff").family
    assert challenger.family != skeptic.family

    with pytest.raises(RuntimeError, match="VIS_RED_MODEL_ID"):
        asyncio.run(server.client.ask(challenger, "sys", "hi"))
    with pytest.raises(RuntimeError, match="VIS_RED2_MODEL_ID"):
        asyncio.run(server.client.ask(skeptic, "sys", "hi"))

    monkeypatch.setenv("VIS_RED_BASE_URL", "http://127.0.0.1:28036/v1")
    monkeypatch.setenv("VIS_RED_API_KEY", "red1-key")
    monkeypatch.setenv("VIS_RED_MODEL_ID", "sovereign-red-1")
    monkeypatch.setenv("VIS_RED2_BASE_URL", "http://127.0.0.1:28037/v1")
    monkeypatch.setenv("VIS_RED2_API_KEY", "red2-key")
    monkeypatch.setenv("VIS_RED2_MODEL_ID", "sovereign-red-2")

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append((str(request.url), request.headers.get("authorization"), body["model"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": f"OK:{body['model']}"}}]})

    async def run_both():
        c = server.AdvisoryClient()
        await c.http.aclose()
        c.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            r1 = await c.ask(challenger, "sys", "challenge")
            r2 = await c.ask(skeptic, "sys", "challenge")
            return r1, r2
        finally:
            await c.close()

    r1, r2 = asyncio.run(run_both())
    assert (r1, r2) == ("OK:sovereign-red-1", "OK:sovereign-red-2")
    assert calls == [
        ("http://127.0.0.1:28036/v1/chat/completions", "Bearer red1-key", "sovereign-red-1"),
        ("http://127.0.0.1:28037/v1/chat/completions", "Bearer red2-key", "sovereign-red-2"),
    ]
