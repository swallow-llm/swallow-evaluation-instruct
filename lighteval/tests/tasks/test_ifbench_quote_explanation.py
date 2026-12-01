from lighteval.tasks.extended.ifbench import instructions as I


def test_quote_explanation_does_not_crash_on_punctuation_only():
    c = I.QuoteExplanationChecker("format:quote_unquote")
    c.build_description()
    assert c.check_following("1.") is True  # used to raise IndexError
    assert c.check_following('He said "hi" and left.') is True
    assert c.check_following('Ends with a quote "hi"') is False
    assert c.check_following('Two quotes "a""b" here.') is False
