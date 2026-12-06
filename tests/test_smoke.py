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
    assert by_id["neon"].provider == "google"
    assert by_id["neon"].model_id == "gemini-4-neon"
    assert by_id["hydrogen"].provider == "google"
    assert by_id["hydrogen"].model_id == "gemini-4-hydrogen"
    assert raw["defaults"]["staff_model"] == "neon"
    assert raw["defaults"]["red_team"] == ["hydrogen"]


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
