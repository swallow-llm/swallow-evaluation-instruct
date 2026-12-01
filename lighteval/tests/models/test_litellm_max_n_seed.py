import pytest

litellm = pytest.importorskip("litellm")

from litellm.utils import ModelResponse  # noqa: E402

from lighteval.models import litellm_model  # noqa: E402
from lighteval.models.litellm_model import LiteLLMClient  # noqa: E402
from lighteval.models.model_input import GenerationParameters  # noqa: E402


def make_client(**generation):
    client = LiteLLMClient.__new__(LiteLLMClient)
    client.generation_parameters = GenerationParameters(**generation)
    client.model, client.provider, client.base_url, client.api_key = "hosted_vllm/m", "hosted_vllm", "http://x", "EMPTY"
    client.reasoning_parser = None
    client.http_client = None  # __init__ を通さないので，#145 で追加された属性を補う
    client.API_MAX_RETRY, client.API_RETRY_SLEEP = 1, 0
    return client


def run(monkeypatch, client, num_samples):
    sent = []

    def fake_completion(**kwargs):
        n = kwargs.get("n", 1)  # API の既定値は n=1
        sent.append((n, kwargs.get("seed")))
        return ModelResponse(choices=[{"index": i, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": "x"}} for i in range(n)])

    monkeypatch.setattr(litellm_model.litellm, "completion", fake_completion)
    response = client._LiteLLMClient__call_api([{"role": "user", "content": "q"}], False, None, num_samples, [])
    return sent, response


def test_n_is_omitted_when_one(monkeypatch):
    # OpenAI GPT-6.2 などは n を一切受け付けないので，n=1 のときは送らない
    keys = []
    monkeypatch.setattr(litellm_model.litellm, "completion", lambda **kw: keys.append(set(kw)) or ModelResponse(
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}]))
    make_client(max_n=1)._LiteLLMClient__call_api([{"role": "user", "content": "q"}], False, None, 2, [])
    assert keys and all("n" not in k for k in keys)


def test_max_n_sends_a_different_seed_per_call(monkeypatch):
    sent, response = run(monkeypatch, make_client(seed=0, temperature=0.6, max_n=1), 4)
    assert sent == [(1, 0), (1, 1), (1, 2), (1, 3)]
    assert len(response.choices) == 4


def test_without_max_n_one_call_with_n(monkeypatch):
    sent, _ = run(monkeypatch, make_client(seed=0, temperature=0.6), 4)
    assert sent == [(4, 0)]


def test_no_seed_is_left_unset(monkeypatch):
    sent, _ = run(monkeypatch, make_client(temperature=0.6, max_n=1), 2)
    assert sent == [(1, None), (1, None)]
