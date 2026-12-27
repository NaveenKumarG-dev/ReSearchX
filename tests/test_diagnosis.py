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
