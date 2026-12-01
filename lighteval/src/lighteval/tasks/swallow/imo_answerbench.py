from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
import lighteval.tasks.default_prompts as prompt
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.sample_metric_utils import create_passk_metrics, create_majk_metrics, powers_of_two_up_to_n
from lighteval.utils.utils import wrap_gold
from copy import deepcopy

def imo_answerbench_prompt_fn(line, task_name: str = None):
    # Prompt template adapted from
    # - simple-evals: https://github.com/openai/simple-evals/blob/6e84f4e2aed6b60f6a0c7b8f06bbbf4bfde72e58/math_eval.py#L17
    # - Llama 3: https://huggingface.co/datasets/meta-llama/Llama-3.2-1B-Instruct-evals/viewer/Llama-3.2-1B-Instruct-evals__math__details?views%5B%5D=llama_32_1b_instruct_evals__math__details
    # Note that it is important to have the final answer in a box for math-verify to work correctly
    MATH_QUERY_TEMPLATE = """
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem.

{Question}
""".strip()
    return Doc(
        task_name=task_name,
        query=MATH_QUERY_TEMPLATE.format(Question=line["Problem"]),
        choices=[wrap_gold(line["Short Answer"])],
        gold_index=0,
    )

imo_answerbench_swallow = LightevalTaskConfig(
    name="imo_answerbench",
    suite=["swallow"],
    prompt_function=imo_answerbench_prompt_fn,
    hf_repo="tokyotech-llm/IMO-Bench",
    hf_subset="answerbench",
    hf_avail_splits=["test"],
    hf_filter=lambda x: x["Verifiable"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=None,
    metric=[Metrics.latex_gold_metric],
    version=1,
)

# No filtering, to include all problems (including non-verifiable ones)
imo_answerbench_full = deepcopy(imo_answerbench_swallow)
imo_answerbench_full.name = "imo_answerbench_full"
imo_answerbench_full.hf_filter = None

# Pass@K and Maj@K variant
lst_imo_answerbench_swallow_passk_majk = []
for num_samples in [4, 8, 16, 32, 64, 128, 256]:
    lst_k = powers_of_two_up_to_n(num_samples)
    # Metricsクラスに属するSampleLevelMetricを指定する場合は .value をつける
    _lst_pass_at_k_metrics = create_passk_metrics(base_metric=Metrics.latex_gold_metric.value, k_values=lst_k, num_samples=num_samples)
    _lst_maj_at_k_metrics = create_majk_metrics(base_metric=Metrics.latex_gold_metric.value, k_values=lst_k, num_samples=num_samples)

    task_config = deepcopy(imo_answerbench_swallow)
    task_config.name = f"imo_answerbench_N{num_samples}"
    task_config.metric = _lst_pass_at_k_metrics + _lst_maj_at_k_metrics
    lst_imo_answerbench_swallow_passk_majk.append(task_config)
