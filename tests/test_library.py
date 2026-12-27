from io import BytesIO

import numpy as np
import pytest
from reportlab.pdfgen.canvas import Canvas

from researchx.library import Library, LibraryError, encoder


def pdf(*pages):
    buf = BytesIO()
    canvas = Canvas(buf)
    for page in pages:
        for line, text in enumerate(page.splitlines()):
            canvas.drawString(36, 750 - 20 * line, text)
        canvas.showPage()
    canvas.save()
    return buf.getvalue()


class Model:
    def embed(self, texts, **kwargs):
        return (np.ones(384) for t in texts)

    query_embed = embed


def test_import():
    lib = Library(Model())
    data = pdf("Abstract", "", "Evaluation used Orion17 data.")
    p = lib.add("one.pdf", data)
    assert p.skipped == (2,)
    assert lib.add("duplicate.pdf", data) == p
    q = lib.add("one.pdf", pdf("Other work"))
    assert q.name != p.name
    assert lib.search(["Orion17"], [p.id])[0].metadata["page"] == 3
    assert len(lib.search(["Abstract"], [q.id])) == 1
    for invalid in (b"bad", pdf("")):
        with pytest.raises(LibraryError):
            lib.add("bad.pdf", invalid)


def test_atomic():
    lib = Library(Model())
    lib.model.embed = lambda *args, **kw: iter([np.ones(384)])
    with pytest.raises(ValueError):
        lib.add("two.pdf", pdf("one", "two"))
    for table in ("passages", "words"):
        assert lib.store.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
    assert not lib.papers


@pytest.mark.integration
def test_semantics():
    lib = Library(encoder())
    a = lib.add(
        "a.pdf",
        pdf("River flow and sediment", "The automobile consumes less gasoline."),
    )
    b = lib.add("b.pdf", pdf("Distant galaxies are rotating."))
    docs = lib.search(["fuel efficient car"], [a.id, b.id])
    assert docs[0].metadata["page"] == 2
    assert (
        len(
            {
                d.metadata["id"]
                for d in lib.search(["river", "car"], [a.id, b.id], 2, True)
            }
        )
        == 2
    )


def test_subquery_coverage():
    lib = Library(Model())
    paper = lib.add(
        "study.pdf", pdf("Abstract", "Overview", "Methodology", "Limitations")
    )
    docs = lib.search(
        ["methodology", "limitations"], [paper.id], limit=2, balanced=True
    )
    assert {doc.metadata["page"] for doc in docs} == {3, 4}
