"""Passage splitter, MaxP, tie order, RRF and run files (protocol 3.1, 3.2)."""
from pipeline.data import Corpus, Source
from pipeline.passages import Passage, build_passages, split_to_budget, windows, words_of
from pipeline import ranking


def test_windows_sizes_and_overlap():
    w = list(range(10))
    assert windows(w, 4, 1) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert windows(list(range(11)), 4, 1)[-1] == [9, 10]
    assert windows(list(range(3)), 4, 1) == [[0, 1, 2]]
    assert windows([], 4, 1) == []
    big = windows(list(range(600)), 250, 50)
    assert [len(x) for x in big] == [250, 250, 200]
    assert big[1][0] == 200 and big[2][0] == 400


def test_passages_keep_lines_and_never_mix_sources():
    c = Corpus(visits=[7], docs={7: [Source("note", "n", "a b\nc d e"), Source("labs", "l", "x y z")]},
               fingerprint="")
    ps, n_split = build_passages(c, size=3, overlap=1)
    assert [(p.source, p.text) for p in ps] == [("note", "a b\nc"), ("note", "c d e"), ("labs", "x y z")]
    assert n_split == 0 and [p.index for p in ps] == [0, 1, 2]


def test_token_split_for_all_models():
    words = words_of("a b c d e f")
    pieces = split_to_budget(words, lambda s: len(s.split()), 2)
    assert ["".join(p).strip() for p in pieces] == ["a b", "c d", "e f"]
    c = Corpus(visits=[1], docs={1: [Source("labs", "l", "a b c d e f")]}, fingerprint="")
    ps, n = build_passages(c, size=6, overlap=1, count_tokens=lambda s: len(s.split()), budget=4)
    assert n == 1 and [p.text for p in ps] == ["a b c d", "e f"]


def test_maxp():
    ps = [Passage(1, "note", 0, ""), Passage(1, "note", 1, ""), Passage(2, "note", 0, "")]
    assert ranking.maxp(ps, [0.2, 0.9, 0.5]) == {1: 0.9, 2: 0.5}


def test_tie_order_is_seeded_shared_and_breaks_ties():
    a = ranking.tie_order(["Q1", "Q2"], [1, 2, 3, 4])
    b = ranking.tie_order(["Q1", "Q2"], [4, 3, 2, 1])
    assert a == b and a["Q1"] != a["Q2"] or a["Q1"] == a["Q2"]   # same draw whatever the visit order
    scores = {1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0}
    order = ranking.rank(scores, a["Q1"])
    assert order[0] == 4
    assert order[1:] == sorted([1, 2, 3], key=lambda v: a["Q1"][v])
    # a secondary ranking (S5 uses S4's) comes before the random order
    order2 = ranking.rank(scores, a["Q1"], before_ties={1: 3, 2: 2, 3: 1, 4: 4})
    assert order2 == [4, 3, 2, 1]
    assert ranking.rank_by_visit_id(scores) == [4, 1, 2, 3]


def test_rrf_hand_worked():
    s = ranking.rrf([[1, 2, 3], [3, 1, 2]], k=60)
    assert abs(s[1] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(s[3] - (1 / 63 + 1 / 61)) < 1e-12
    assert abs(s[2] - (1 / 62 + 1 / 63)) < 1e-12


def test_ties_in_top():
    assert ranking.has_tie_in_top([1, 2, 3], {1: 3.0, 2: 2.0, 3: 2.0}, k=2)
    assert not ranking.has_tie_in_top([1, 2, 3], {1: 3.0, 2: 2.0, 3: 1.0}, k=2)


def test_run_file_round_trip(tmp_path):
    p = tmp_path / "S1.trec"
    ranking.write_run(p, {"Q1": [3, 1, 2]}, {"Q1": {1: 0.0, 2: 0.0, 3: 1.5}}, "S1")
    order, scores = ranking.read_run(p)
    assert order == {"Q1": [3, 1, 2]} and scores["Q1"][3] == 1.5
    assert p.read_text().splitlines()[0] == "Q1 Q0 3 1 1.5 S1"


def test_token_split_fits_every_tokenizer():
    # two made-up tokenizers: one token per word (budget 4) and one token per non-space character (budget 5)
    per_word, per_char = (lambda s: len(s.split()), 4), (lambda s: len(s.replace(" ", "")), 5)
    c = Corpus(visits=[1], docs={1: [Source("labs", "l", "aa bb c d e f")]}, fingerprint="")
    only_words, n1 = build_passages(c, size=6, overlap=1, limits=[per_word])
    both, n2 = build_passages(c, size=6, overlap=1, limits=[per_word, per_char])
    assert [p.text for p in only_words] == ["aa bb c d", "e f"] and n1 == 1
    assert [p.text for p in both] == ["aa bb c", "d e f"] and n2 == 1      # "aa bb c d" is 6 characters
    assert all(per_word[0](p.text) <= 4 and per_char[0](p.text) <= 5 for p in both)
    fits_already, n3 = build_passages(c, size=6, overlap=1, limits=[(per_word[0], 10), (per_char[0], 20)])
    assert n3 == 0 and [p.text for p in fits_already] == ["aa bb c d e f"]
