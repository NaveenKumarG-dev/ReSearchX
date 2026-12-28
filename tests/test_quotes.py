from researchx.verification import resolve_quote


def test_resolve_quote_unicode_resilient_and_verbatim():
    passage = "The authors\u2019 ef\ufb01cient model\u2014trained on Orion\u201117\u2014scored 83%."
    matched = resolve_quote(
        "The authors' efficient model-trained on Orion-17-scored 83%.", passage
    )
    # Must return the EXACT verbatim source substring, preserving original glyphs.
    assert matched == passage
    # Must still reject fabricated or too-short quotes.
    assert resolve_quote("scored 99%", passage) is None
    assert resolve_quote("The author", passage) is None


def test_quote_rejects_partial_ligature_and_changed_sign():
    assert resolve_quote("indings are robust", "\ufb01ndings are robust") is None
    assert resolve_quote("Change was +20% in total", "Change was -20% in total") is None
    assert resolve_quote("The result was 12.5%", "The result was 12.6%") is None
