from .white_lists import *
from .funcs import micro_average, average_in_one_task, pick


# Aggregate Config
# - Each entry must have 'display_name', 'func', and 'target'. 'target' must have 'task_key' and 'is_category'.
# - Each entry may have 'func_args' matching its 'func'.
AGGREGATE_CONF = [
    # JMMLU
    {
        'display_name': 'jmmlu_social_sciences', 
        'func': micro_average, 
        'func_args': {
            'metric_key': 'extractive_match', 
            'white_list': JMMLU_SOCIAL_SCIENCES
        }, 
        'target': {
            'task_key': 'swallow|swallow_jmmlu|0'
        },
    },
    {
        'display_name': 'jmmlu_humanities', 
        'func': micro_average, 
        'func_args': {
            'metric_key': 'extractive_match', 
            'white_list': JMMLU_HUMANITIES
        }, 
        'target': {
            'task_key': 'swallow|swallow_jmmlu|0'
        },
    },
    {
        'display_name': 'jmmlu_stem', 
        'func': micro_average, 
        'func_args': {
            'metric_key': 'extractive_match', 
            'white_list': JMMLU_STEM
        }, 
        'target': {
            'task_key': 'swallow|swallow_jmmlu|0'
        },
    },
    {
        'display_name': 'jmmlu_other', 
        'func': micro_average, 
        'func_args': {
            'metric_key': 'extractive_match', 
            'white_list': JMMLU_OTHERS
        }, 
        'target': {
            'task_key': 'swallow|swallow_jmmlu|0'
        },
    },
    {
        'display_name': 'jmmlu', 
        'func': micro_average, 
        'func_args': {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|swallow_jmmlu|0'
        },
    },

    # JHumanEval
    {
        'display_name': 'jhumaneval_pass@1', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@1:10'
        }, 
        'target': {
            'task_key': 'swallow|swallow_jhumaneval|0'
        },
    },
    {
        'display_name': 'jhumaneval_pass@10', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@10:10'
        }, 
        'target': {
            'task_key': 'swallow|swallow_jhumaneval|0'
        },
    },

    # MMLU Prox Japanese
    {
        "display_name": "mmlu_prox_japanese_business",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_BUSINESS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_law",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_LAW,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_psychology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_PSYCHOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_biology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_BIOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_chemistry",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_CHEMISTRY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_history",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_HISTORY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_other",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_OTHER,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_health",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_HEALTH,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_economics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_ECONOMICS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_math",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_MATH,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_physics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_PHYSICS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_computer_science",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_COMPUTER_SCIENCE,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_philosophy",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_PHILOSOPHY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese_engineering",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_JAPANESE_ENGINEERING,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },
    {
        "display_name": "mmlu_prox_japanese",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match"
        },
        "target": {
            "task_key": "swallow|mmlu_prox_japanese|0",
        },
    },

    # MMLU Prox English
    {
        "display_name": "mmlu_prox_english_business",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_BUSINESS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_law",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_LAW,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_psychology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_PSYCHOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_biology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_BIOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_chemistry",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_CHEMISTRY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_history",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_HISTORY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_other",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_OTHER,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_health",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_HEALTH,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_economics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_ECONOMICS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_math",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_MATH,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_physics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_PHYSICS,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_computer_science",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_COMPUTER_SCIENCE,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_philosophy",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_PHILOSOPHY,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english_engineering",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PROX_ENGLISH_ENGINEERING,
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },
    {
        "display_name": "mmlu_prox_english",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match"
        },
        "target": {
            "task_key": "swallow|mmlu_prox_english|0",
        },
    },

    # MMLU Pro English
    {
        "display_name": "mmlu_pro_english_business",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_BUSINESS,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_law",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_LAW,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_psychology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_PSYCHOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_biology",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_BIOLOGY,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_chemistry",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_CHEMISTRY,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_history",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_HISTORY,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_other",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_OTHER,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_health",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_HEALTH,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_economics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_ECONOMICS,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_math",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_MATH,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_physics",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_PHYSICS,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_computer_science",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_COMPUTER_SCIENCE,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_philosophy",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_PHILOSOPHY,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english_engineering",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_PRO_ENGLISH_ENGINEERING,
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },
    {
        "display_name": "mmlu_pro_english",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match"
        },
        "target": {
            "task_key": "swallow|mmlu_pro_english|0",
        },
    },

    # MMLU English
    {
        "display_name": "mmlu_english_stem",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_ENGLISH_STEM,
        },
        "target": {
            "task_key": "swallow|mmlu_english|0",
        },
    },
    {
        "display_name": "mmlu_english_humanities",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_ENGLISH_HUMANITIES,
        },
        "target": {
            "task_key": "swallow|mmlu_english|0",
        },
    },
    {
        "display_name": "mmlu_english_social_sciences",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_ENGLISH_SOCIAL_SCIENCES,
        },
        "target": {
            "task_key": "swallow|mmlu_english|0",
        },
    },
    {
        "display_name": "mmlu_english_other",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match",
            "white_list": MMLU_ENGLISH_OTHER,
        },
        "target": {
            "task_key": "swallow|mmlu_english|0",
        },
    },
    {
        "display_name": "mmlu_english",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match"
        },
        "target": {
            "task_key": "swallow|mmlu_english|0",
        },
    },

    # Japanese MTBench
    {
        "display_name": "japanese_mtbench_coding",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_coding_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_extraction",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_extraction_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_humanities",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_humanities_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_math",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_math_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_reasoning",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_reasoning_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_roleplay",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_roleplay_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_stem",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_stem_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_writing",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_writing_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_first_turn",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_turn_1_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_second_turn",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_turn_2_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_average",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_avg"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_coding_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_coding"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_extraction_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_extraction"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_humanities_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_humanities"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_math_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_math"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_reasoning_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_reasoning"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_roleplay_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_roleplay"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_stem_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_stem"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_writing_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_writing"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },
    {
        "display_name": "japanese_mtbench_average_japanese_ratio",
        "func": pick,
        "func_args": {
            "metric_key": "japanese_ratio_overall"
        },
        "target": {
            "task_key": "swallow|japanese_mt_bench|0,swallow|japanese_mt_bench_truncate_6144|0"
        },
    },

    # English MTBench
    {
        "display_name": "english_mtbench_coding",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_coding_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_extraction",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_extraction_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_humanities",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_humanities_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_math",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_math_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_reasoning",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_reasoning_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_roleplay",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_roleplay_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_stem",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_stem_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_writing",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_writing_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_first_turn",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_turn_1_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_second_turn",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_turn_2_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    {
        "display_name": "english_mtbench_average",
        "func": pick,
        "func_args": {
            "metric_key": "judge_score_overall_avg"
        },
        "target": {
            "task_key": "swallow|english_mt_bench|0"
        },
    },
    # JEMHopQA
    {
        "display_name": "jemhopqa_cot_f1_score_quasi",
        "func": pick,
        "func_args": {
            'metric_key': 'f1_score_quasi'
        }, 
        'target': {
            'task_key': 'swallow|jemhopqa_cot|0'
        }
    },
    {
        "display_name": "jemhopqa_cot_f1_score",
        "func": pick,
        "func_args": {
            'metric_key': 'f1_score'
        }, 
        'target': {
            'task_key': 'swallow|jemhopqa_cot|0'
        }
    },
    # WMT20 En-Ja
    {
        "display_name": "wmt20_en_ja_bleu",
        "func": pick,
        "func_args": {
            'metric_key': 'bleu'
        }, 
        'target': {
            'task_key': 'swallow|wmt20:en-ja|0'
        }
    },
    {
        "display_name": "wmt20_en_ja_bleu_lmevalja",
        "func": pick,
        "func_args": {
            'metric_key': 'bleu_lmevalja'
        }, 
        'target': {
            'task_key': 'swallow|wmt20:en-ja|0'
        }
    },
    # WMT20 Ja-En
    {
        "display_name": "wmt20_ja_en_bleu",
        "func": pick,
        "func_args": {
            'metric_key': 'bleu'
        }, 
        'target': {
            'task_key': 'swallow|wmt20:ja-en|0'
        }
    },
    # M-IFEval 日本語版
    {
        "display_name": "mifeval_ja_inst_level_strict_acc",
        "func": pick,
        "func_args": {
            'metric_key': 'inst_level_strict_acc'
        }, 
        'target': {
            'task_key': 'swallow|mifeval_ja|0'
        }
    },
    {
        "display_name": "mifeval_ja_average",
        "func": average_in_one_task,        
        "func_args": {
            "metric_key_list": M_IFEVAL
        },
        'target': {
            'task_key': 'swallow|mifeval_ja|0'
        }
    },
    # MCLM MATH-100 日本語サブセット (=MATH-500邦訳版)
    {
        "display_name": "mclm_math_100_japanese",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|math_100_japanese|0'
        }
    },
    # BenchMAX Science Reasoning 日本語版 (=GPQA邦訳版)
    {
        "display_name": "gpqa_main_ja",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|swallow_gpqa_ja|0'
        }
    },
    # HellaSwag
    {
        "display_name": "swallow_hellaswag",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|hellaswag|0'
        }
    },
    # GPQA - Diamond subset
    {
        "display_name": "gpqa_diamond",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|gpqa:diamond|0'
        }
    },
    # MATH-500
    {
        "display_name": "math_500",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|math_500|0'
        }
    },
    # AIME 2024--2026
    # タスク名を aime:{24,25,26} に変更したので --tasks "swallow|aime|0" で実行すればよい
    # スコア一覧表の Task列には swallow:aime:24:0, swallow:aime:25:0, swallow:aime:26:0 と表示される
    {
        "display_name": "aime_2024_2025",
        "func": micro_average,
        "func_args": {
            'metric_key': 'extractive_match',
            'white_list': ['24', '25'],
        },
        'target': {
            'task_key': 'swallow|aime|0'
        }
    },
    {
        "display_name": "aime_2026",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        },
        'target': {
            'task_key': 'swallow|aime:26|0'
        }
    },
    {
        "display_name": "aime_2024_2026",
        "func": micro_average,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|aime|0'
        }
    },
    # LiveCodeBench v5 & v6 の設問
    # 指標名を Pass@k:10 （=10回試行で推定したPass@1）に変更した
    {
        "display_name": "livecodebench_v5_v6_pass@1",
        "func": pick,
        "func_args": {
            'metric_key': 'codegen_pass@1:10'
        }, 
        'target': {
            'task_key': 'swallow|lcb:codegeneration_v5_v6|0'
        }
    },
    {
        "display_name": "livecodebench_v5_v6_pass@10",
        "func": pick,
        "func_args": {
            'metric_key': 'codegen_pass@10:10'
        }, 
        'target': {
            'task_key': 'swallow|lcb:codegeneration_v5_v6|0'
        }
    },
    # HumanEval
    {
        'display_name': 'humaneval_pass@1', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@1:10'
        }, 
        'target': {
            'task_key': 'swallow|humaneval|0'
        },
    },
    {
        'display_name': 'humaneval_pass@10', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@10:10'
        }, 
        'target': {
            'task_key': 'swallow|humaneval|0'
        },
    },
    # HumanEvalPlus
    {
        'display_name': 'humanevalplus_pass@1', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@1:10'
        }, 
        'target': {
            'task_key': 'swallow|humanevalplus|0'
        },
    },
    {
        'display_name': 'humanevalplus_pass@10', 
        'func': pick, 
        'func_args': {
            'metric_key': 'humaneval_pass@10:10'
        }, 
        'target': {
            'task_key': 'swallow|humanevalplus|0'
        },
    },
    # JGPQA (=LLM-jpによるGPQA邦訳版)
    {
        "display_name": "jgpqa_diamond",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|jgpqa:diamond|0'
        }
    },
    # JamC-QA
    {
        "display_name": "jamcqa",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|jamcqa|0'
        }
    },
    {
        "display_name": "jamcqa_cot",
        "func": pick,
        "func_args": {
            'metric_key': 'extractive_match'
        }, 
        'target': {
            'task_key': 'swallow|jamcqa_cot|0'
        }
    },
    # ここから下に新しいベンチマークを追加しないでください
]

# Pass@K, Maj@K, Avg@K の定義．数が多すぎるので自動で追加します
NUM_SAMPLE = 32
_AGGREGATE_CONF = []
lst_dict_sampling_metric_tasks = [
    {
        "task_id": "swallow|jgpqa_N{num_sample}:diamond|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "jgpqa_diamond_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|swallow_gpqa_ja_N{num_sample}|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "gpqa_main_ja_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|math_100_japanese_N{num_sample}|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "mclm_math_100_japanese_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|gpqa_N{num_sample}:diamond|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "gpqa_diamond_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|math_500_N{num_sample}|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "math_500_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|aime_N{num_sample}|0",
        "func": micro_average,
        "metric_prefix": "extractive_match",
        "func_args": {
            "white_list": ["24", "25"],
        },
        "display_name": "aime_2024_2025_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|aime_N{num_sample}:26|0",
        "func": pick,
        "metric_prefix": "extractive_match",
        "display_name": "aime_2026_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|aime_N{num_sample}|0",
        "func": micro_average,
        "metric_prefix": "extractive_match",
        "display_name": "aime_2024_2026_{metric}@{num_k}:{num_sample}",
    },
    {
        "task_id": "swallow|imo_answerbench_N{num_sample}|0",
        "func": micro_average,
        "metric_prefix": "extractive_match",
        "display_name": "imo_answerbench_{metric}@{num_k}:{num_sample}",
    }
]
for config in lst_dict_sampling_metric_tasks:
    task_id = config["task_id"]
    metric_prefix = config["metric_prefix"]
    display_name = config["display_name"]
    function = config["func"]
    for metric in ["pass", "maj", "avg"]:
        for num_k in [1, 2, 4, 8, 16, 32]:
            _cfg = {
                "display_name": display_name.format(metric=metric, num_k=num_k, num_sample=NUM_SAMPLE),
                "func": function,
                "func_args": {
                    "metric_key": f"{metric_prefix}_{metric}@{num_k}:{NUM_SAMPLE}",
                    **config.get("func_args", {}),
                },
                "target": {
                    "task_key": task_id.format(num_sample=NUM_SAMPLE)
                }
            }
            _AGGREGATE_CONF.append(_cfg)

AGGREGATE_CONF.extend(_AGGREGATE_CONF)

AGGREGATE_CONF += [
    # IFBench
    {
        "display_name": "ifbench_inst_level_strict_acc",
        "func": pick,
        "func_args": {
            'metric_key': 'inst_level_strict_acc'
        }, 
        'target': {
            'task_key': 'swallow|ifbench_singleturn|0'
        }
    },
    {
        "display_name": "ifbench_average",
        "func": average_in_one_task,        
        "func_args": {
            "metric_key_list": IFBENCH
        },
        'target': {
            'task_key': 'swallow|ifbench_singleturn|0'
        }
    },
    # ここから下に新しいベンチマークを追加しないでください
]

# Pass@1:4 の定義（MATH-100-Ja, GPQA:diamond, AIME24--26）
AGGREGATE_CONF += [
    {
        "display_name": "mclm_math_100_japanese_pass@1:4",
        "func": pick,
        "func_args": {
            "metric_key": "extractive_match_pass@1:4"
        },
        "target": {
            "task_key": "swallow|math_100_japanese_N4|0"
        }
    },
    {
        "display_name": "gpqa_diamond_pass@1:4",
        "func": pick,
        "func_args": {
            "metric_key": "extractive_match_pass@1:4"
        },
        "target": {
            "task_key": "swallow|gpqa_N4:diamond|0"
        }
    },
    {
        "display_name": "aime_2024_2025_pass@1:4",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match_pass@1:4",
            "white_list": ["24", "25"],
        },
        "target": {
            "task_key": "swallow|aime_N4|0"
        }
    },
    {
        "display_name": "aime_2026_pass@1:4",
        "func": pick,
        "func_args": {
            "metric_key": "extractive_match_pass@1:4"
        },
        "target": {
            "task_key": "swallow|aime_N4:26|0"
        }
    },
    {
        "display_name": "aime_2024_2026_pass@1:4",
        "func": micro_average,
        "func_args": {
            "metric_key": "extractive_match_pass@1:4"
        },
        "target": {
            "task_key": "swallow|aime_N4|0"
        }
    },
    # PolyMath-Ja
    # 難易度 medium, high, top および high+top 平均の4指標を追加
    {
        "display_name": "polymath_ja_medium",
        "func": pick,
        "func_args": {'metric_key': 'extractive_match'}, 
        'target': {'task_key': 'swallow|polymath_japanese:medium|0'}
    },
    {
        "display_name": "polymath_ja_high",
        "func": pick,
        "func_args": {'metric_key': 'extractive_match'}, 
        'target': {'task_key': 'swallow|polymath_japanese:high|0'}
    },
    {
        "display_name": "polymath_ja_top",
        "func": pick,
        "func_args": {'metric_key': 'extractive_match'}, 
        'target': {'task_key': 'swallow|polymath_japanese:top|0'}
    },
    {
        "display_name": "polymath_ja_high_top",
        "func": micro_average,
        "func_args": {
            'metric_key': 'extractive_match',
            "white_list": ["high", "top"]}, 
        'target': {'task_key': 'swallow|polymath_japanese|0'}
    },
    # LiveCodeBench v6 の設問
    {
        "display_name": "livecodebench_v6_pass@1",
        "func": pick,
        "func_args": {
            'metric_key': 'codegen_pass@1:10'
        }, 
        'target': {
            'task_key': 'swallow|lcb:codegeneration_v6|0'
        }
    },
    {
        "display_name": "livecodebench_v6_pass@10",
        "func": pick,
        "func_args": {
            'metric_key': 'codegen_pass@10:10'
        }, 
        'target': {
            'task_key': 'swallow|lcb:codegeneration_v6|0'
        }
    },
    # IMO AnswerBench
    {
        "display_name": "imo_answerbench",
        "func": pick,
        "func_args": {'metric_key': 'extractive_match'},
        'target': {'task_key': 'swallow|imo_answerbench|0'}
    },
    # 新しいベンチマークはここに追加していってください
]

# 新しいベンチマークはここに追加していってください
AGGREGATE_CONF += []
