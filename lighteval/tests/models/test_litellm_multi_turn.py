import itertools

import pytest

pytest.importorskip("litellm")

from litellm.utils import ModelResponse  # noqa: E402

from lighteval.models.litellm_model import LiteLLMClient  # noqa: E402
from lighteval.models.model_input import GenerationParameters  # noqa: E402
from lighteval.tasks.requests import GreedyUntilMultiTurnRequest  # noqa: E402


def make_client(calls):
    client = LiteLLMClient.__new__(LiteLLMClient)
    client.generation_parameters = GenerationParameters()  # no global temperature: the presets apply
    client.CONCURENT_CALLS = 20
    client.tok_encode = lambda text: [0] * len(str(text))
    counter = itertools.count()

    def fake_call_api(prompt, return_logits, max_new_tokens, num_samples, stop_sequence):
        question = prompt[-1]["content"].split()[0]
        answers = [f"{question}-ans{next(counter)}" for _ in range(num_samples)]
        calls.append({"prompt": prompt, "n": num_samples, "temperature": client.generation_parameters.temperature,
                      "answers": answers})
        return ModelResponse(choices=[{"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": a}}
                                      for i, a in enumerate(answers)])

    client._LiteLLMClient__call_api = fake_call_api
    return client


def make_request(name, padding, temperature, num_samples=2):
    q1 = f"{name}1 " + "x " * padding
    return GreedyUntilMultiTurnRequest(
        task_name="mt", sample_index=0, request_index=0, metric_categories=[], stop_sequence=[], generation_size=None,
        context=[[{"role": "user", "content": q1}],
                 [{"role": "user", "content": q1}, {"role": "assistant", "content": "{model_response}"},
                  {"role": "user", "content": f"{name}2"}]],
        temperature=temperature, num_samples=num_samples)


def test_preset_temperature_follows_its_own_question():
    calls = []
    requests = [make_request("writing", 1, 0.7), make_request("math", 50, 0.0), make_request("coding", 10, 0.1)]
    make_client(calls).greedy_until_multi_turn(requests)
    used = {c["prompt"][0]["content"].split()[0]: c["temperature"] for c in calls}
    assert used == {"writing1": 0.7, "math1": 0.0, "coding1": 0.1}


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("num_samples", [1, 3])
def test_calls_and_conversations(temperature, num_samples):
    calls = []
    (response,) = make_client(calls).greedy_until_multi_turn([make_request("writing", 1, temperature, num_samples)])
    turn1, turn2 = response.result
    assert len(turn1) == num_samples and len(turn2) == num_samples
    assert all(c["temperature"] == temperature for c in calls)
    turn1_calls = [c for c in calls if len(c["prompt"]) == 1]
    turn2_calls = [c for c in calls if len(c["prompt"]) == 3]

    if temperature == 0 or num_samples == 1:
        # one n=1 call per turn; at temperature 0 the answer is duplicated (vLLM rejects n>1 with greedy sampling)
        assert [c["n"] for c in turn1_calls] == [1] and [c["n"] for c in turn2_calls] == [1]
        assert len(set(turn1)) == 1 and len(set(turn2)) == 1
    else:
        # turn 1: one call with n=num_samples; turn 2: one n=1 call per sample
        assert [c["n"] for c in turn1_calls] == [num_samples]
        assert [c["n"] for c in turn2_calls] == [1] * num_samples
        assert len(set(turn1)) == num_samples and len(set(turn2)) == num_samples

    # the turn-2 answer of sample j was generated from sample j's own turn-1 answer
    context_of_answer = {}
    for c in turn2_calls:
        context_of_answer[c["answers"][0]] = c["prompt"][1]["content"]
    for j in range(num_samples):
        assert context_of_answer[turn2[j]] == turn1[j]


def test_turn_one_failure_fills_missing_samples_with_empty_string():
    calls = []
    client = make_client(calls)
    fake_call_api = client._LiteLLMClient__call_api

    def failing_turn_one(prompt, return_logits, max_new_tokens, num_samples, stop_sequence):
        if len(prompt) == 1:  # turn 1: the API failed after retries and returned an empty response (one choice)
            return ModelResponse()
        return fake_call_api(prompt, return_logits, max_new_tokens, num_samples, stop_sequence)

    client._LiteLLMClient__call_api = failing_turn_one
    (response,) = client.greedy_until_multi_turn([make_request("writing", 1, 0.7, num_samples=3)])
    turn1, turn2 = response.result
    assert turn1 == ["", "", ""]
    assert len(turn2) == 3 and all(t for t in turn2)
    # the turn-2 context of each sample holds the empty string, not "None"
    assert [c["prompt"][1]["content"] for c in calls] == ["", "", ""]


def test_none_content_becomes_empty_string():
    calls = []
    client = make_client(calls)

    def none_content(prompt, return_logits, max_new_tokens, num_samples, stop_sequence):
        calls.append({"prompt": prompt})
        return ModelResponse(choices=[{"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}
                                      for i in range(num_samples)])

    client._LiteLLMClient__call_api = none_content
    (response,) = client.greedy_until_multi_turn([make_request("writing", 1, 0.7, num_samples=3)])
    assert response.result == [["", "", ""], ["", "", ""]]
    assert [c["prompt"][1]["content"] for c in calls if len(c["prompt"]) == 3] == ["", "", ""]
