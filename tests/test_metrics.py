from whispertype.metrics import align, cer, edit_distance, report


def test_edit_distance():
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "abc") == 3


def test_cer_perfect():
    assert cer("今天天气不错", "今天天气不错。") == 0.0


def test_cer_one_error():
    r = report("今天天气不错", "今天天汽不错")
    assert r["edits"] == 1
    assert abs(r["cer"] - 1 / 6) < 1e-9


def test_cer_ignores_punct_and_space():
    assert cer("你好，世界", "你 好 世 界") == 0.0


def test_align_breaks_down_sub_del_ins():
    r = align("今天天气不错", "今天天汽不")
    assert (r["substitutions"], r["deletions"], r["insertions"]) == (1, 1, 0)
    assert r["edits"] == 2


def test_align_counts_insertion():
    r = align("你好", "你好啊")
    assert (r["substitutions"], r["deletions"], r["insertions"]) == (0, 0, 1)
    assert r["cer"] == 0.5


def test_report_keeps_breakdown():
    r = report("今天天气不错", "今天天汽不错")
    assert (r["substitutions"], r["deletions"], r["insertions"]) == (1, 0, 0)
    assert r["edits"] == 1
