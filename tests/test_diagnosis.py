import pytest

from evaluation.diagnosis import variants
from researchx.neural import fused_order


@pytest.mark.parametrize("size", [1, 4, 5, 9, 16, 32])
def test_ablations_never_duplicate_evidence(size):
    logits = [float(i % 3) for i in range(size)]
    baseline = fused_order(logits[:16]) + list(range(16, size))
    rankings = dict(variants(logits, [("p", i // 2) for i in range(size)]))
    assert rankings["rrf16"] == baseline
    for name, order in rankings.items():
        assert sorted(order) == list(range(size))
        if name.startswith("lead_"):
            assert set(order[:5]) == set(baseline[:5])
            assert order[5:] == baseline[5:]


def test_margin_breaks_rank_tie_without_changing_coverage():
    from researchx.neural import search_order

    # The first-stage and neural ranks disagree, with the same two permutations.
    assert fused_order([0, 0.01]) == fused_order([0, 9]) == [0, 1]
    assert search_order([0, 0.01]) == [0, 1]
    assert search_order([0, 9]) == [1, 0]


@pytest.mark.parametrize("n", range(1, 17))
def test_production_membership_and_legacy_replay(n):
    from random import Random

    from researchx.neural import search_order

    rng = Random(n)
    for _ in range(30):
        logits = [rng.uniform(-12, 10) for _ in range(n)]
        old = fused_order(logits)
        new = search_order(logits)
        assert set(old[:5]) == set(new[:5])
        assert old[5:] == new[5:]
        assert sorted(new) == list(range(n))
