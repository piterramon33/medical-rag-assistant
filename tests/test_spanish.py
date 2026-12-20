"""Spanish support: tokenization, language detection, retrieval and answers in Spanish."""

from pathlib import Path

import pytest

from medrag import CorpusIndex, MedicalRAG
from medrag.models import DISCLAIMERS
from medrag.retrieval import HybridRetriever
from medrag.text import (
    detect_language,
    expand_query,
    fold,
    query_terms,
    split_sentences,
    tokenize,
)

SPANISH_CORPUS = Path(__file__).parent.parent / "data" / "sample_corpus_es"
ENGLISH_CORPUS = Path(__file__).parent.parent / "data" / "sample_corpus"


@pytest.fixture(scope="module")
def es_index() -> CorpusIndex:
    corpus = CorpusIndex()
    corpus.ingest(SPANISH_CORPUS)
    return corpus


@pytest.fixture()
def es_rag(es_index: CorpusIndex) -> MedicalRAG:
    return MedicalRAG(es_index, current_year=2026)


def test_accents_are_folded_not_split():
    assert fold("Presión Arterial Ñandú") == "presion arterial nandu"
    # Before Spanish support "presión" was cut into "presi" and "n".
    assert tokenize("presión", language="es") == tokenize("presion", language="es")
    assert "presion" in tokenize("La presión arterial", language="es")


def test_spanish_stemmer_folds_plural_gender_and_infinitive():
    def stem(word: str) -> str:
        (token,) = tokenize(word, language="es")
        return token

    assert stem("antibióticos") == stem("antibiótico")
    assert stem("pacientes") == stem("paciente")
    assert stem("presiones") == stem("presión")
    assert stem("séptica") == stem("séptico")
    assert stem("controlar") == stem("controle")
    assert stem("sglt2") == "sglt2"  # alphanumerics are left alone


def test_spanish_stopwords_are_dropped():
    assert tokenize("el tratamiento de la sepsis en los adultos", language="es") == [
        tokenize("tratamiento", language="es")[0],
        tokenize("sepsis", language="es")[0],
        tokenize("adultos", language="es")[0],
    ]


def test_language_detection():
    assert detect_language("¿Cuál es el vasopresor de primera línea?") == "es"
    assert detect_language("Which vasopressor is first-line in septic shock?") == "en"
    assert detect_language("noradrenalina", default="es") == "es"  # no signal: default


def test_spanish_abbreviations_and_filler():
    assert "hipertensión arterial" in expand_query("objetivo en HTA", "es")
    assert "hipertensión arterial" not in expand_query("objetivo en HTA", "en")
    terms = query_terms("¿Qué se recomienda dar en la sepsis?", "es")
    assert terms == [tokenize("sepsis", language="es")[0]]


def test_sentence_splitting_handles_spanish_punctuation():
    assert split_sentences("Mida el lactato. ¿Persiste la hipotensión? Él decide.") == [
        "Mida el lactato.",
        "¿Persiste la hipotensión?",
        "Él decide.",
    ]


def test_documents_get_their_language(es_index: CorpusIndex):
    assert {d.language for d in es_index.documents.values()} == {"es"}
    english = CorpusIndex()
    english.ingest(ENGLISH_CORPUS)
    assert {d.language for d in english.documents.values()} == {"en"}


def test_language_is_detected_when_not_declared(tmp_path: Path):
    (tmp_path / "nota.md").write_text(
        "# Nota\n\nLa metformina es el tratamiento de primera línea en la mayoría de los "
        "adultos con diabetes tipo 2.\n",
        encoding="utf-8",
    )
    corpus = CorpusIndex()
    (document,) = corpus.ingest(tmp_path)
    assert document.language == "es"


def test_spanish_retrieval_finds_the_right_section(es_index: CorpusIndex):
    top = HybridRetriever(es_index).retrieve("¿Cuál es el vasopresor de primera línea en el shock séptico?")[0]
    assert top.document.doc_id == "protocolo-sepsis-manejo-inicial"
    assert top.chunk.section == "Vasopresores"


def test_spanish_abbreviation_question_is_answered(es_rag: MedicalRAG):
    answer = es_rag.ask("¿Cuál es el objetivo de PA en pacientes con HTA?")
    assert not answer.abstained
    assert "130/80" in answer.text()
    assert answer.language == "es"
    assert answer.disclaimer == DISCLAIMERS["es"]


def test_spanish_out_of_scope_question_abstains_in_spanish(es_rag: MedicalRAG):
    answer = es_rag.ask("¿Cómo se trata la malaria en el embarazo?")
    assert answer.abstained
    assert answer.text().startswith("Las fuentes indexadas no contienen evidencia suficiente")
    assert "malaria" in answer.confidence.rationale[0]


def test_mixed_library_reads_each_question_in_its_language():
    corpus = CorpusIndex()
    corpus.ingest(ENGLISH_CORPUS)
    corpus.ingest(SPANISH_CORPUS)
    rag = MedicalRAG(corpus, current_year=2026)

    spanish = rag.ask("¿Cuál es el vasopresor de primera línea en el shock séptico?")
    assert spanish.citations[0].doc_id == "protocolo-sepsis-manejo-inicial"
    assert "noradrenalina" in spanish.text().lower()

    english = rag.ask("Which vasopressor is first-line in septic shock?")
    assert english.citations[0].doc_id == "sepsis-initial-management-protocol"
    assert english.language == "en"


def test_abbreviation_the_library_uses_counts_as_one_idea(es_index: CorpusIndex, es_rag: MedicalRAG):
    weights = HybridRetriever(es_index).term_weights("¿Se puede combinar un IECA con un ARA II?")
    assert "ieca" in weights
    assert "enzim" not in weights and "angiotensin" not in weights  # implied by "ieca"

    assert "No combine un IECA con un ARA II." in es_rag.ask(
        "¿Se puede combinar un IECA con un ARA II?"
    ).text()
    assert "1 y 2 semanas" in es_rag.ask(
        "¿Cuándo se controla la creatinina tras iniciar un IECA?"
    ).text()


def test_abbreviation_finds_documents_that_only_spell_it_out(tmp_path: Path):
    (tmp_path / "a.md").write_text(
        "---\nlanguage: es\n---\n# Nota A\n\nEl IECA se suspende en caso de angioedema.\n",
        encoding="utf-8",
    )
    (tmp_path / "b.md").write_text(
        "---\nlanguage: es\n---\n# Nota B\n\nEl inhibidor de la enzima convertidora de "
        "angiotensina puede causar tos seca.\n",
        encoding="utf-8",
    )
    corpus = CorpusIndex()
    corpus.ingest(tmp_path)
    answer = MedicalRAG(corpus, current_year=2026).ask("¿El IECA puede causar tos?")
    assert "tos seca" in answer.text()
    assert not any("ieca" in warning.lower() for warning in answer.warnings)


@pytest.mark.parametrize(
    "question",
    [
        "¿Qué vacunas se recomiendan en los adultos mayores?",
        "¿Cómo se trata la depresión en adultos?",
        "¿Cuál es el tratamiento de primera línea de la epilepsia?",
    ],
)
def test_question_about_a_topic_the_library_never_mentions_is_refused(
    es_rag: MedicalRAG, question: str
):
    assert es_rag.ask(question).abstained
