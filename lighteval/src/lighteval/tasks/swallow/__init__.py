# ベンチマークの追加について
# 1. ./swallow/*.py を作成して LightevalTaskConfig のインスタンスを定義してください．
# Config の suite に "swallow" を含めてください．
# 2. # ./swallow/*.py から LightevalTaskConfig のインスタンスを import して SWALLOW_TASKS に追加してください．
# (配列の場合は SWALLOW_TASKS.extend() で追加してください)

# 以上の設定を行うと lighteval 実行時引数で `swallow|{ベンチマーク名}` が使えるようになります． `--custom-tasks` の指定は不要です．

from .mclm_MATH_100_japanese import math_100_japanese, lst_math_100_japanese_passk_majk
from .jmmlu import JMMLU_SUBSET_TASKS
from .japanese_mt_bench.main import (
    mt_bench_japanese_swallow,
    mt_bench_japanese_swallow_gpt4o_judge,
    mt_bench_japanese_swallow_truncate_6144,
)
from .jhumaneval import jhumaneval

from .hellaswag import hellaswag_generative
from .jemhopqa import jemhopqa, jemhopqa_cot
from .gpqa_ja import gpqa_ja_instruct_lighteval, lst_gpqa_ja_instruct_passk_majk
from .wmt20 import wmt20_enja_swallow, wmt20_jaen_swallow
from .mmlu_prox_japanese import mmlu_prox_japanese_tasks
from .mmlu_prox_english import mmlu_prox_english_tasks
from .mmlu_pro_english import mmlu_pro_english_tasks
from .mmlu_english import mmlu_english_tasks
from .english_mt_bench.main import mt_bench_english_swallow, mt_bench_english_swallow_gpt4o_judge
from .mifeval_ja.main import mifeval_ja
from .gpqa import gpqa_diamond_instruct_swallow, lst_gpqa_diamond_instruct_swallow_passk_majk
from .aime import aime_24_swallow, aime_25_swallow, aime_26_swallow, lst_aime_swallow_passk_majk
from .math_500 import math_500_swallow, lst_math_500_swallow_passk_majk
from .lcb_swallow import lcb_swallow_tasks
from .humaneval_series import humaneval, humanevalplus
from .jgpqa import lst_jgpqa_tasks, lst_jgpqa_passk_majk
from .jamcqa import jamcqa_task, jamcqa_cot_task
from .ifbench import ifbench
from .polymath_japanese import lst_polymath_japanese_tasks, lst_polymath_japanese_passk_majk
from .imo_answerbench import imo_answerbench_swallow, imo_answerbench_full, lst_imo_answerbench_swallow_passk_majk

TASKS_TABLE = [
    math_100_japanese,
    hellaswag_generative,
    jhumaneval,
    gpqa_ja_instruct_lighteval,
    jemhopqa,
    jemhopqa_cot,
    wmt20_enja_swallow,
    wmt20_jaen_swallow,
    mt_bench_japanese_swallow,
    mt_bench_japanese_swallow_gpt4o_judge,
    mt_bench_japanese_swallow_truncate_6144,
    mt_bench_english_swallow,
    mt_bench_english_swallow_gpt4o_judge,
    mifeval_ja,
    gpqa_diamond_instruct_swallow,
    math_500_swallow,
    aime_24_swallow,
    aime_25_swallow,
    aime_26_swallow,
    humaneval,
    humanevalplus,
    jamcqa_task,
    jamcqa_cot_task,
    ifbench,
    imo_answerbench_swallow,
    imo_answerbench_full,
]
TASKS_TABLE.extend(JMMLU_SUBSET_TASKS)
TASKS_TABLE.extend(mmlu_prox_japanese_tasks)
TASKS_TABLE.extend(mmlu_prox_english_tasks)
TASKS_TABLE.extend(mmlu_pro_english_tasks)
TASKS_TABLE.extend(mmlu_english_tasks)
TASKS_TABLE.extend(lcb_swallow_tasks)
TASKS_TABLE.extend(lst_jgpqa_tasks)
TASKS_TABLE.extend(lst_polymath_japanese_tasks)

# Pass@K and Maj@K variants
TASKS_TABLE.extend(lst_gpqa_diamond_instruct_swallow_passk_majk)
TASKS_TABLE.extend(lst_math_500_swallow_passk_majk)
TASKS_TABLE.extend(lst_aime_swallow_passk_majk)
TASKS_TABLE.extend(lst_gpqa_ja_instruct_passk_majk)
TASKS_TABLE.extend(lst_math_100_japanese_passk_majk)
TASKS_TABLE.extend(lst_jgpqa_passk_majk)
TASKS_TABLE.extend(lst_polymath_japanese_passk_majk)
TASKS_TABLE.extend(lst_imo_answerbench_swallow_passk_majk)
