import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from schemalink_engine import llm

FORMAT = {"type": "json_schema", "json_schema": {"name": "X", "schema": {"type": "object"}}}


@pytest.fixture
def ollama(monkeypatch):
    seen = []
    reply = {"finish_reason": "stop"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({
                "id": "1", "object": "chat.completion", "created": 1, "model": "x",
                "choices": [{"index": 0, "finish_reason": reply["finish_reason"],
                             "message": {"role": "assistant", "content": "{}"}}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "_clients", {})
    yield seen, reply
    server.shutdown()


@pytest.mark.parametrize("model", llm.QWEN_MODELS)
def test_the_selected_qwen_model_is_called_without_an_openai_key(ollama, monkeypatch, model):
    monkeypatch.setenv("SCHEMALINK_MODEL", model)
    llm.complete([{"role": "user", "content": "hi"}], FORMAT)
    llm.complete([{"role": "user", "content": "hi"}], FORMAT, model=llm.relationship_model())
    for path, body in ollama[0]:
        assert path == "/v1/chat/completions"
        assert (body["model"], body["temperature"], body["reasoning_effort"]) == (model, 0, "none")
        assert body["response_format"] == FORMAT
        assert '{"type": "object"}' in body["messages"][-1]["content"]
    assert len(ollama[0]) == 2


def test_truncated_and_unreachable_models_stop_the_extraction(ollama, monkeypatch):
    monkeypatch.setenv("SCHEMALINK_MODEL", "qwen3.5:35b")
    ollama[1]["finish_reason"] = "length"
    with pytest.raises(llm.ModelError, match="incomplete"):
        llm.complete([], FORMAT)
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    with pytest.raises(llm.ModelError, match="unavailable"):
        llm.complete([], FORMAT)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_an_unknown_model_is_rejected_instead_of_replaced(version):
    import production_server

    response = production_server.app.test_client().post(
        f"/engine/api/{version}/extract",
        json={"schema": "id: x", "text": "x", "model": "qwen-unknown"},
    )
    assert response.status_code == 400
    assert "qwen-unknown" in response.get_json()["error"]
