"""The one place where the engine calls a language model.

Qwen models run on an Ollama server (OLLAMA_BASE_URL); every other model is
called on OpenAI. Both speak the same chat completions API.
"""
import json
import os

from openai import OpenAI, OpenAIError

from schemalink_engine.api_key_manager import APIKeyManager

QWEN_MODELS = ("qwen3.5:35b", "qwen3.5:9b", "qwen3.5:122b")
# Long enough for a large model to be loaded into memory first
QWEN_TIMEOUT_SECONDS = 600
QWEN_MAX_TOKENS = 8192

_clients = {}


class ModelError(SystemExit):
    """Stops the extraction.

    The pipeline catches Exception class by class, which would turn a model
    that cannot be reached into an apparently successful, empty extraction.
    """

    def __init__(self, message):
        # Python prints the message on stderr and exits with code 1
        super().__init__(f"❌ {message}")


def selected_model() -> str:
    """The model of this run: SCHEMALINK_MODEL, else the saved setting."""
    return os.environ.get("SCHEMALINK_MODEL") or APIKeyManager().get_gpt_model()


def relationship_model() -> str:
    return os.environ.get("SCHEMALINK_MODEL") or APIKeyManager().get_relationship_model()


def _client(model):
    provider = "ollama" if model in QWEN_MODELS else "openai"
    if provider not in _clients:
        if provider == "ollama":
            base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435").rstrip("/")
            _clients[provider] = OpenAI(
                api_key="ollama",  # required by the client, ignored by Ollama
                base_url=f"{base}/v1",
                timeout=QWEN_TIMEOUT_SECONDS,
                max_retries=1,
            )
        else:
            api_key = APIKeyManager().get_api_key()
            if not api_key:
                raise ModelError(
                    "No OpenAI API key found! Set it with: schemalink api-key set <your-key>"
                )
            _clients[provider] = OpenAI(api_key=api_key)
    return _clients[provider]


def complete(messages, response_format, model=None):
    """Return the chat completion for a JSON-schema constrained request."""
    model = model or selected_model()
    params = {
        "model": model,
        "messages": messages,
        "response_format": response_format,
        "temperature": 0,
    }
    client = _client(model)
    if model not in QWEN_MODELS:
        return client.chat.completions.create(**params)

    # Ollama constrains structure and enums, but unlike OpenAI it neither shows
    # the schema to the model nor enforces its patterns: spell it out.
    schema = json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False)
    params["messages"] = [
        *messages,
        {
            "role": "user",
            "content": "Answer with JSON that follows this JSON schema, "
            f"including its descriptions and patterns:\n{schema}",
        },
    ]

    try:
        response = client.chat.completions.create(
            **params, max_tokens=QWEN_MAX_TOKENS, reasoning_effort="none"
        )
    except OpenAIError as exc:
        raise ModelError(f"{model} is unavailable: {exc}") from exc
    if response.choices[0].finish_reason == "length":
        raise ModelError(f"{model} returned an incomplete answer. Try a shorter text.")
    return response
