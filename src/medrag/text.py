"""Text utilities: tokenization, query expansion and sentence splitting, in English and Spanish.

Everything here is dependency-free so the lexical pipeline runs anywhere. Tokens are
accent-folded ("presión" and "presion" are the same token) and then normalized with the
rules of the text's language: English folds simple plurals; Spanish uses a light stemmer
that folds plurals, gender and the infinitive ending so "antibióticos" matches
"antibiótico" and "controlar" matches "controle".
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

ENGLISH = "en"
SPANISH = "es"
LANGUAGES = (ENGLISH, SPANISH)

STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me more
    most my no nor not of off on once only or other our ours out over own same she should so some
    such than that the their theirs them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours
    """.split()
)

# Accent-folded, so they compare against folded tokens.
SPANISH_STOPWORDS = frozenset(
    """
    a al algo algun alguna algunas alguno algunos ante antes aquel aquella aquellas aquello
    aquellos aqui asi aun cada como con contra cual cuales cualquier cuando de del desde donde
    durante e el ella ellas ello ellos en entre era eran eres es esa esas ese eso esos esta
    estaba estan estar estas este esto estos fue fueron ha han has hasta hay la las le les lo
    los mas me mi mis mismo misma mismos mismas mucho muy nada ni no nos nosotros o os otra
    otras otro otros para pero poco por porque pues que quien quienes se sea sean segun ser si
    sido sin sino sobre son su sus tal tambien tan tanto te ti tiene tienen todo toda todos
    todas tras tu tus u un una unas uno unos usted ustedes vez y ya yo
    """.split()
)

# Clinical shorthand expanded at query time so "HTN" still matches "hypertension".
# Deliberately small and conservative: only unambiguous abbreviations belong here.
ABBREVIATIONS: dict[str, str] = {
    "htn": "hypertension",
    "bp": "blood pressure",
    "t2dm": "type 2 diabetes",
    "dm2": "type 2 diabetes",
    "t1dm": "type 1 diabetes",
    "ckd": "chronic kidney disease",
    "chf": "heart failure",
    "hf": "heart failure",
    "ascvd": "atherosclerotic cardiovascular disease",
    "afib": "atrial fibrillation",
    "copd": "chronic obstructive pulmonary disease",
    "abx": "antibiotics",
    "acei": "ace inhibitor",
    "ccb": "calcium channel blocker",
    "sglt2i": "sglt2 inhibitor",
    "glp1": "glp-1 receptor agonist",
    "hba1c": "hba1c glycated hemoglobin",
    "map": "mean arterial pressure",
    "ivf": "intravenous fluids",
    "uti": "urinary tract infection",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "aki": "acute kidney injury",
}

# Spanish clinical shorthand, keyed by the accent-folded lowercase abbreviation.
SPANISH_ABBREVIATIONS: dict[str, str] = {
    "hta": "hipertensión arterial",
    "pa": "presión arterial",
    "ta": "tensión arterial presión arterial",
    "pam": "presión arterial media",
    "dm2": "diabetes tipo 2",
    "erc": "enfermedad renal crónica",
    "irc": "insuficiencia renal crónica enfermedad renal crónica",
    "ira": "insuficiencia renal aguda",
    "ic": "insuficiencia cardíaca",
    "icc": "insuficiencia cardíaca",
    "fa": "fibrilación auricular",
    "epoc": "enfermedad pulmonar obstructiva crónica",
    "iam": "infarto agudo de miocardio",
    "acv": "accidente cerebrovascular",
    "itu": "infección del tracto urinario",
    "tvp": "trombosis venosa profunda",
    "tep": "tromboembolismo pulmonar",
    "atb": "antibióticos",
    "ieca": "inhibidor de la enzima convertidora de angiotensina",
    "aine": "antiinflamatorio no esteroideo",
    "hba1c": "hba1c hemoglobina glicosilada",
}

_ABBREVIATIONS_BY_LANGUAGE = {ENGLISH: ABBREVIATIONS, SPANISH: SPANISH_ABBREVIATIONS}
_STOPWORDS_BY_LANGUAGE = {ENGLISH: STOPWORDS, SPANISH: SPANISH_STOPWORDS}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NO_STRIP_SUFFIXES = ("ss", "us", "is")
_VOWELS = frozenset("aeiou")

# Split after sentence punctuation when the next sentence starts with a capital (accented
# capitals included), a digit, a bracket or a Spanish opening mark.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÜÑ0-9(\[¿¡])")
_ABBREV_END_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|vs|approx|aprox|Dr|Dra|Sr|Sra|Fig|No|et al|p\. ej)\.)$", re.IGNORECASE
)


def fold(text: str) -> str:
    """Lowercase and strip diacritics: "Presión Arterial" -> "presion arterial"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_en(token: str) -> str:
    """Fold simple plurals so 'antibiotics' and 'antibiotic' match."""
    if len(token) > 3 and token.endswith("s") and not token.endswith(_NO_STRIP_SUFFIXES):
        return token[:-1]
    return token


def _normalize_es(token: str) -> str:
    """Light Spanish stemmer: plural, then infinitive ending, then final gender vowel.

    Applied identically to passages and queries, so "pacientes" and "paciente" both become
    "pacient", "antibióticos" and "antibiótico" become "antibiotic", and "controlar" and
    "controle" become "control". It does not conjugate verbs or handle irregular forms.
    """
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("es") and len(token) > 4 and token[-3] not in _VOWELS:
        token = token[:-2]  # presiones -> presion, meses -> mes
    elif token.endswith("s") and token[-2] in _VOWELS:
        token = token[:-1]  # antibioticos -> antibiotico
    if len(token) > 5 and token[-2:] in ("ar", "er", "ir"):
        token = token[:-2]  # controlar -> control
    if len(token) > 4 and token[-1] in "aeo":
        token = token[:-1]  # antibiotico -> antibiotic, septica -> septic
    return token


def _normalize(token: str, language: str = ENGLISH) -> str:
    return _normalize_es(token) if language == SPANISH else _normalize_en(token)


def detect_language(text: str, default: str = ENGLISH) -> str:
    """Guess English or Spanish from stopwords and Spanish-only characters.

    Returns ``default`` when the text gives no signal either way (a bare term list).
    """
    lowered = text.lower()
    spanish_marks = sum(lowered.count(ch) for ch in "ñ¿¡áéíóú")
    words = _TOKEN_RE.findall(fold(text))
    spanish = sum(w in SPANISH_STOPWORDS and w not in STOPWORDS for w in words) + spanish_marks
    english = sum(w in STOPWORDS and w not in SPANISH_STOPWORDS for w in words)
    if spanish > english:
        return SPANISH
    if english > spanish:
        return ENGLISH
    return default


def tokenize(text: str, *, keep_stopwords: bool = False, language: str = ENGLISH) -> list[str]:
    """Fold case and accents, split on non-alphanumerics, drop stopwords, normalize."""
    # Single letters are noise ("patient's" -> "s"); single digits matter ("type 2").
    tokens = [t for t in _TOKEN_RE.findall(fold(text)) if len(t) > 1 or t.isdigit()]
    if not keep_stopwords:
        stopwords = _STOPWORDS_BY_LANGUAGE.get(language, STOPWORDS)
        tokens = [t for t in tokens if t not in stopwords]
    return [_normalize(t, language) for t in tokens]


def expand_query(query: str, language: str = ENGLISH) -> str:
    """Append the long form of any known clinical abbreviation found in the query."""
    table = _ABBREVIATIONS_BY_LANGUAGE.get(language, ABBREVIATIONS)
    additions = [table[tok] for tok in _TOKEN_RE.findall(fold(query)) if tok in table]
    return f"{query} {' '.join(additions)}" if additions else query


# Words that shape a question but carry no clinical content. Dropped from queries only,
# so they neither match passages nor count as "missing" when scoring coverage.
QUERY_FILLER = frozenset(
    """
    recommend recommended recommendation best current currently according tell explain describe
    please give list mean say said state stated advise advised advice suggest suggested per
    guideline guidance evidence patient adult give given giving quickly soon fast often much
    many usually typically generally need needed use used using get make made take taken
    offer offered
    """.split()
)

# Accent-folded Spanish question words, mirroring QUERY_FILLER.
SPANISH_QUERY_FILLER = frozenset(
    """
    recomienda recomiendan recomendado recomendada recomendacion recomendaciones recomendable
    mejor actual actualmente dime explica explicar describe describir favor indica indican
    indicado aconseja aconsejan aconsejado aconsejable sugiere sugieren sugerido guia guias
    evidencia paciente pacientes adulto adultos rapido rapidamente pronto frecuencia mucho
    muchos mucha muchas cuanto cuanta cuantos cuantas normalmente generalmente usualmente
    necesita necesario usar usa usan uso utiliza utilizar obtener hacer hace hacen tomar dar
    da dan dice dicen decir debe deben deberia deberian puede pueden puedo conviene ofrece ofrecer hay que
    """.split()
)

_FILLER_BY_LANGUAGE = {ENGLISH: QUERY_FILLER, SPANISH: SPANISH_QUERY_FILLER}


def abbreviations_in(query: str, language: str = ENGLISH) -> set[str]:
    """Normalized abbreviation tokens in the query that ``expand_query`` spelled out."""
    table = _ABBREVIATIONS_BY_LANGUAGE.get(language, ABBREVIATIONS)
    return {_normalize(t, language) for t in _TOKEN_RE.findall(fold(query)) if t in table}


def long_forms(query: str, language: str = ENGLISH) -> dict[str, frozenset[str]]:
    """Each abbreviation in the query mapped to the normalized terms of its long form."""
    table = _ABBREVIATIONS_BY_LANGUAGE.get(language, ABBREVIATIONS)
    forms: dict[str, frozenset[str]] = {}
    for word in _TOKEN_RE.findall(fold(query)):
        if word in table:
            abbreviation = _normalize(word, language)
            terms = frozenset(tokenize(table[word], language=language)) - {abbreviation}
            if terms:
                forms[abbreviation] = terms
    return forms


def mentions(term: str, tokens: Collection[str], forms: dict[str, frozenset[str]]) -> bool:
    """Whether tokens contain a term, or the complete long form of an abbreviation."""
    return term in tokens or (term in forms and forms[term].issubset(tokens))


def query_terms(query: str, language: str = ENGLISH) -> list[str]:
    """Distinct content terms of the (expanded) query, in first-seen order."""
    filler_words = _FILLER_BY_LANGUAGE.get(language, QUERY_FILLER)
    filler = {_normalize(fold(word), language) for word in filler_words}
    seen: dict[str, None] = {}
    for term in tokenize(expand_query(query, language), language=language):
        if term not in filler:
            seen.setdefault(term, None)
    return list(seen)


def surface_forms(query: str, language: str = ENGLISH) -> dict[str, str]:
    """Map each normalized query term back to the word as the user typed it (lowercased).

    Used for messages: "not found: embarazo" reads better than the stem "embaraz".
    """
    forms: dict[str, str] = {}
    for word in re.findall(r"\w+", expand_query(query, language).lower()):
        tokens = tokenize(word, language=language)
        if tokens:
            forms.setdefault(tokens[0], word)
    return forms


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking on common abbreviations."""
    text = " ".join(text.split())
    if not text:
        return []
    sentences: list[str] = []
    buffer = ""
    for part in _SENTENCE_RE.split(text):
        buffer = f"{buffer} {part}".strip() if buffer else part
        if _ABBREV_END_RE.search(buffer):
            continue  # "e.g." etc. is not a sentence boundary; keep accumulating
        sentences.append(buffer)
        buffer = ""
    if buffer:
        sentences.append(buffer)
    return sentences


def word_count(text: str) -> int:
    return len(text.split())
