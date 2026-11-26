from pathlib import Path

from medrag import CorpusIndex, DocType
from medrag.ingest import infer_doc_type, load_document, parse_front_matter
from medrag.text import expand_query, query_terms, split_sentences

DOC = """---
title: "Asthma Care: A Test Guideline"
doc_type: guideline
organization: Test Body
year: 2021
synthetic: true
---

> [!CAUTION]
> This notice must not be indexed.

# Asthma Care

Intro sentence one. Intro sentence two, e.g. with an abbreviation. Intro sentence three.

## Treatment

### Relievers

- Offer a reliever inhaler.
- Review inhaler technique.

| Step | Drug |
|------|------|
| 1 | Reliever |
"""


def test_front_matter_keeps_colons_in_values():
    meta, body = parse_front_matter(DOC)
    assert meta["title"] == "Asthma Care: A Test Guideline"
    assert meta["year"] == "2021"
    assert body.lstrip().startswith("> [!CAUTION]")


def test_load_document_metadata_sections_and_alert_skipping(tmp_path: Path):
    path = tmp_path / "asthma.md"
    path.write_text(DOC, encoding="utf-8")
    document, chunks = load_document(path, root=tmp_path)

    assert document.doc_id == "asthma"
    assert document.doc_type is DocType.GUIDELINE
    assert document.year == 2021 and document.synthetic
    assert not any("must not be indexed" in c.text for c in chunks)
    assert {c.section for c in chunks} == {None, "Treatment > Relievers"}
    relievers = next(c for c in chunks if c.section == "Treatment > Relievers")
    assert "- Offer a reliever inhaler.\n- Review inhaler technique." in relievers.text
    assert "1 | Reliever" in relievers.text and "---" not in relievers.text


def test_chunks_respect_word_budget_and_overlap(tmp_path: Path):
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(30)]
    path = tmp_path / "long.txt"
    path.write_text(" ".join(sentences), encoding="utf-8")
    _, chunks = load_document(path, max_words=40, overlap_units=1)

    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 40 for c in chunks)
    # The last sentence of each chunk opens the next one.
    assert chunks[1].text.startswith(split_sentences(chunks[0].text)[-1])


def test_doc_type_inferred_from_folder_then_filename():
    assert infer_doc_type(None, Path("protocols/sepsis.md")) is DocType.PROTOCOL
    assert infer_doc_type(None, Path("misc/aspirin-trial.pdf")) is DocType.RESEARCH_PAPER
    assert infer_doc_type("Research Paper", Path("x.md")) is DocType.RESEARCH_PAPER
    assert infer_doc_type(None, Path("notes.md")) is DocType.OTHER


def test_index_round_trip_and_replace(tmp_path: Path, index: CorpusIndex):
    target = tmp_path / "index.json"
    index.save(target)
    loaded = CorpusIndex.load(target)
    assert loaded.documents == index.documents
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in index.chunks]

    before = len(loaded.chunks)
    document = next(iter(loaded.documents.values()))
    loaded.add(document, [c for c in loaded.chunks if c.doc_id == document.doc_id])
    assert len(loaded.chunks) == before  # re-adding a document replaces it


def test_sentence_splitting_and_query_terms():
    assert split_sentences("Give fluids, e.g. crystalloid. Then reassess.") == [
        "Give fluids, e.g. crystalloid.",
        "Then reassess.",
    ]
    assert "hypertension" in expand_query("first-line for HTN")
    # Stopwords and question filler are dropped; plurals are folded.
    assert query_terms("What antibiotics are recommended for the patient?") == ["antibiotic"]
