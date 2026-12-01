import itertools
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from lighteval.models.model_input import GenerationParameters  # noqa: E402
from lighteval.models.vllm.vllm_model import VLLMModel  # noqa: E402
from lighteval.tasks.requests import GreedyUntilMultiTurnRequest  # noqa: E402


class FakeTokenizer:
    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=False, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [[ord(c) for c in t] for t in text]}
        return {"input_ids": [ord(c) for c in text]}


def make_model(calls, temperature=None):
    model = VLLMModel.__new__(VLLMModel)
    model._config = SimpleNamespace(generation_parameters=GenerationParameters(temperature=temperature), reasoning_parser=None)
    model._tokenizer = FakeTokenizer()
    model._add_special_tokens = False
    model._max_length = 10_000
    model.use_chat_template = True
    counter = itertools.count()

    def fake_generate(inputs, max_new_tokens, stop_tokens, returns_logits, num_samples):
        outputs = []
        for ids in inputs:
            prompt = "".join(chr(i) for i in ids)
            question = prompt.split("|")[-1]
            answers = [f"{question}-ans{next(counter)}" for _ in range(num_samples)]
            calls.append({"prompt": prompt, "n": num_samples, "answers": answers,
                          "temperature": model._config.generation_parameters.temperature})
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(text=a, token_ids=[0]) for a in answers]))
        return outputs

    model._generate = fake_generate
    return model


def make_request(name, temperature, num_samples):
    q1 = f"{name}1"
    return GreedyUntilMultiTurnRequest(
        task_name="mt", sample_index=0, request_index=0, metric_categories=[], stop_sequence=[], generation_size=100,
        context=[q1, q1 + "|{model_response}|" + f"{name}2"], temperature=temperature, num_samples=num_samples)


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("num_samples", [1, 3])
def test_calls_and_conversations(temperature, num_samples):
    calls = []
    (response,) = make_model(calls).greedy_until_multi_turn([make_request("writing", temperature, num_samples)])
    turn1, turn2 = response.result
    assert len(turn1) == num_samples and len(turn2) == num_samples
    assert all(c["temperature"] == temperature for c in calls)
    turn1_calls = [c for c in calls if "|" not in c["prompt"]]
    turn2_calls = [c for c in calls if "|" in c["prompt"]]

    if temperature == 0 or num_samples == 1:
        # one n=1 call per turn; at temperature 0 the answer is duplicated (vLLM rejects n>1 with greedy sampling)
        assert [c["n"] for c in turn1_calls] == [1] and [c["n"] for c in turn2_calls] == [1]
        assert len(set(turn1)) == 1 and len(set(turn2)) == 1
    else:
        # turn 1: one call with n=num_samples; turn 2: one n=1 prompt per sample
        assert [c["n"] for c in turn1_calls] == [num_samples]
        assert [c["n"] for c in turn2_calls] == [1] * num_samples
        assert len(set(turn1)) == num_samples and len(set(turn2)) == num_samples

    # the turn-2 answer of sample j was generated from sample j's own turn-1 answer
    context_of_answer = {c["answers"][0]: c["prompt"].split("|")[1] for c in turn2_calls}
    for j in range(num_samples):
        assert context_of_answer[turn2[j]] == turn1[j]
