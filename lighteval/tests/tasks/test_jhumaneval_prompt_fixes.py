import logging

from lighteval.tasks.swallow.jhumaneval import fix_jhumaneval_prompt, swallow_jhumaneval_prompt_fn


BODY = 'def vowels_count(s):\n    """母音の数を返す"""\n'
# The JHumanEval/64 starter code as published (kogi-jwu/jhumaneval): a leftover FIX note, and the newline after its
# closing quotes is missing, so the starter code is a SyntaxError.
BROKEN = '\nFIX = """\nAdd more test cases.\n"""' + BODY
# As in the original HumanEval/64 (valid Python), i.e. if the dataset fixes only the newline.
NEWLINE_FIXED = '\nFIX = """\nAdd more test cases.\n"""\n\n' + BODY
SOLUTION = "    return sum(c in 'aeiouAEIOU' for c in s) + (s[-1:] in 'yY')\n"


def test_jhumaneval_64_fix_note_is_removed():
    fixed = fix_jhumaneval_prompt("JHumanEval/64", BROKEN)
    assert fixed == BODY
    compile(fixed + SOLUTION, "jhumaneval64", "exec")
    doc = swallow_jhumaneval_prompt_fn(
        {"task_id": "JHumanEval/64", "prompt": BROKEN, "entry_point": "vowels_count", "test": ""}, "swallow_jhumaneval"
    )
    assert "FIX" not in doc.query
    assert BODY in doc.query


def test_warns_when_the_fix_is_not_applied(caplog):
    for fixed_upstream in (NEWLINE_FIXED, BODY):  # the dataset fixed the newline, or removed FIX itself
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert fix_jhumaneval_prompt("JHumanEval/64", fixed_upstream) == fixed_upstream
        assert "JHumanEval/64" in caplog.text and "not applied" in caplog.text


def test_other_tasks_are_unchanged(caplog):
    with caplog.at_level(logging.WARNING):
        assert fix_jhumaneval_prompt("JHumanEval/0", BROKEN) == BROKEN
    assert caplog.text == ""
