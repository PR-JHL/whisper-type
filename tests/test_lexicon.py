import time

import pytest

from whispertype import lexicon, llm
from whispertype.config import Config
from whispertype.metrics import cer, normalize
from whispertype.textproc import apply_text_fix


def _lex(words):
    return lexicon.Lexicon([lexicon.Term(w) for w in words])


def test_empty_lexicon_is_identity():
    lex = _lex([])
    assert lex.correct("王方的电话")[0] == "王方的电话"


def test_exact_homophone_fix():
    lex = _lex(["王芳", "望京", "孙悦"])
    out, edits = lex.correct("王方的号码，王京附近，孙月来了", min_score=1.01,
                             allow_fuzzy=False)
    assert out == "王芳的号码，望京附近，孙悦来了"
    assert len(edits) == 3


def test_exact_keeps_correct_text():
    lex = _lex(["王芳"])
    out, edits = lex.correct("王芳在吗", min_score=1.01, allow_fuzzy=False)
    assert out == "王芳在吗" and not edits


def test_fuzzy_only_when_allowed():
    lex = _lex(["李娜"])
    assert lex.correct("你那上周去杭州", min_score=1.01, allow_fuzzy=False)[0] == "你那上周去杭州"
    out, _ = lex.correct("你那上周去杭州", min_score=0.5, allow_fuzzy=True)
    assert out.startswith("李娜")


def test_no_false_positive_on_general_text():
    lex = _lex(["张伟", "王芳", "李娜", "杭州"])
    text = "今天天气不错，我们下午去公园走走吧。"
    assert lex.correct(text, min_score=0.5, allow_fuzzy=True)[0] == text


def test_alias_mapping():
    lex = lexicon.Lexicon([lexicon.Term("王芳", aliases=["王方"])])
    out, edits = lex.correct("王方的电话")
    assert out == "王芳的电话" and edits[0].src == "王方"


def test_latency_budget():
    lex = _lex([f"术语{i}" for i in range(200)])
    text = "这个方案里梯度下降的部分还要再核对一下，顺便看看正则化和交叉验证。"
    t0 = time.perf_counter()
    for _ in range(50):
        lex.correct(text, min_score=0.5, allow_fuzzy=True)
    per_call = (time.perf_counter() - t0) / 50 * 1000
    assert per_call < 5.0, f"单句纠错 {per_call:.2f}ms 超预算"


def test_load_from_json_and_txt(tmp_path):
    j = tmp_path / "lex.json"
    j.write_text('{"terms": [{"word": "王芳", "weight": 2.0}]}', encoding="utf-8")
    assert len(lexicon.Lexicon.load(j)) == 1
    t = tmp_path / "lex.txt"
    t.write_text("# 注释\n王芳\n杭州\n", encoding="utf-8")
    assert len(lexicon.Lexicon.load(t)) == 2
    assert len(lexicon.Lexicon.load(tmp_path / "missing.json")) == 0


def test_apply_text_fix_respects_config(tmp_path):
    p = tmp_path / "lex.json"
    p.write_text('{"terms": [{"word": "王芳"}]}', encoding="utf-8")
    cfg = Config.load().merged(text_fix="exact", lexicon_path=str(p))
    assert apply_text_fix("王方的电话", cfg) == "王芳的电话"
    cfg_off = Config.load().merged(text_fix="off", lexicon_path=str(p))
    assert apply_text_fix("王方的电话", cfg_off) == "王方的电话"


def test_normalize_v2_unifies_writing():
    pairs = [("三点见面", "3点见面"), ("百分之五十", "50%"), ("十二点五", "12.5"),
             ("二零二六年", "2026年"), ("三十摄氏度", "30℃")]
    for ref, hyp in pairs:
        assert cer(ref, hyp) > 0          # v1：写法差被当成错
        assert cer(ref, hyp, "phase0-v2") == 0
    assert normalize("３点", "phase0-v2") == "3点"  # 全角数字


def test_llm_guard_blocks_added_content():
    orig = "明天下午三点开会"
    ok, reason = llm.guard(orig, "明天下午三点开会。")   # 只加标点
    assert reason is None
    bad, reason = llm.guard(orig, "明天下午三点在会议室开会，请大家准时参加")
    assert bad == orig and reason


def test_llm_guard_strict_rejects_non_homophone():
    orig = "王方的电话号码"
    same_sound, reason = llm.guard(orig, "王芳的电话号码", strict=True)
    assert reason is None and same_sound == "王芳的电话号码"
    other, reason = llm.guard(orig, "王磊的电话号码", strict=True)
    assert other == orig and reason


@pytest.mark.parametrize("text", ["", "。", "AI 模型"])
def test_correct_handles_edge_inputs(text):
    lex = _lex(["模型"])
    out, _ = lex.correct(text, min_score=0.5)
    assert isinstance(out, str)
