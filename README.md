# Medical RAG Assistant

Ask a clinical question, get an answer drawn only from your own library of clinical
guidelines, research papers and treatment protocols. Every statement carries a citation to
the passage that supports it, and every answer carries a confidence score you can inspect.

> [!WARNING]
> **Decision support for qualified healthcare professionals. Not a medical device.**
> This software has not been clinically validated or cleared by any regulator. It can
> retrieve the wrong passage, and a language model can misread a correct one. Verify every
> statement against the cited source before acting on it. The bundled documents are
> **synthetic demo content**, not real guidance.

## What it does

- **Ingests** Markdown, plain text and PDF, and tags each source as a guideline, research
  paper or protocol with its issuing body, year and study design.
- **Retrieves** with BM25 over section-aware passages, optionally fused with local dense
  embeddings by reciprocal rank fusion. Filter by source type and publication year.
- **Synthesizes** an answer with Claude using the API's native citations, so each cited span
  is tied to the exact passage and quote behind it. Without an API key it runs fully offline
  and returns verbatim excerpts instead.
- **Scores confidence** from four measurable signals, shown with the answer.
- **Abstains** when the library does not cover the question, and says which terms it could
  not find.
- **Works in English and Spanish.** Each document and each question is read in its own
  language, with accent folding, a Spanish stemmer and Spanish clinical abbreviations
  (`HTA`, `DM2`, `PAM`, `ERC`, ...). See [Languages](#languages).
- Ships a **CLI**, an **HTTP API** and a small **web UI**.

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/piterramon33/medical-rag-assistant.git
cd medical-rag-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -e ".[llm]"

medrag ingest data/sample_corpus
medrag ask "Which vasopressor is first-line in septic shock?"

# Spanish demo library (index kept separate so the English demo stays as it is)
medrag --index .medrag/es.json ingest data/sample_corpus_es
medrag --index .medrag/es.json ask "¿Cuál es el vasopresor de primera línea en el shock séptico?"
medrag serve        # web UI at http://127.0.0.1:8000, API docs at /docs
```

Out of the box this runs in offline **extractive** mode. To get synthesized answers, set a
Claude API key before `ask` or `serve`:

```bash
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."
```

Output of the `ask` command above, in extractive mode on the demo corpus:

```text
- Norepinephrine is the first-line vasopressor. [1]

Confidence: MODERATE (0.62)
  retrieval_match    0.56  (weight 0.40)
  corroboration      0.50  (weight 0.27)
  evidence_quality   0.80  (weight 0.33)
  - Cited passages contain 3 of 5 key question terms (not found: septic, shock).
  - Supported by 1 source document (1 protocol).
  - Source publication years: 2025.
  - Extractive mode: passages are quoted verbatim and no model has checked that they answer the
    question, so confidence is capped at moderate.

Sources:
  [1] Adult Sepsis Initial Management Protocol (Synthetic Demo Protocol) (protocol; Example
      General Hospital (fictional); 2025; section: Vasopressors; SYNTHETIC DEMO)
Warning: At least one cited source is a synthetic demo document, not real clinical evidence.
```

A question the library does not cover is refused rather than guessed at:

```text
$ medrag ask "How should malaria in pregnancy be treated?"

The indexed sources do not contain enough evidence to answer this question. The closest
passages are listed for reference only.

Confidence: INSUFFICIENT EVIDENCE (0.00)
  - No indexed passage covers enough of the question. Not found in the library: malaria,
    treated.
```

## How it works

```mermaid
flowchart LR
    Q[Clinical question] --> R[Hybrid retrieval<br/>BM25 + optional dense, RRF]
    I[(Index of passages<br/>with source metadata)] --> R
    R --> G{Enough of the<br/>question covered?}
    G -- no --> X[Abstain and name<br/>the missing terms]
    G -- yes --> S[Generate<br/>Claude with citations,<br/>or verbatim excerpts]
    S --> V[Validate citations<br/>against retrieved passages]
    V --> C[Score confidence]
    C --> A[Answer + citations<br/>+ confidence + warnings]
```

1. **Ingestion** (`ingest.py`). Markdown is split by heading, then packed sentence by
   sentence into passages of about 160 words with a one-sentence overlap. Each passage keeps
   its heading path (`Treatment > First-line`) or PDF page number.
2. **Retrieval** (`retrieval.py`). BM25 scores each passage together with its section heading
   and document title. Clinical abbreviations in the question are spelled out (`HTN` also
   searches `hypertension`). At most three passages per document are returned, so one long
   document cannot crowd out a second source.
3. **Evidence gate** (`pipeline.py`). If no passage covers at least 35% of the question's
   weighted terms, the pipeline abstains before any text is generated. In extractive mode it
   also abstains when at least half of that weight is on words no indexed document contains:
   "first-line treatment for epilepsy" must not be answered with another disease's
   first-line treatment.
4. **Generation** (`generation.py`). Each passage is sent to Claude as a separate document
   with citations enabled. The model is told to use only those passages, to flag conflicts
   between sources, and to reply `INSUFFICIENT EVIDENCE` when they fall short. In extractive
   mode, sentences are quoted only if they are nearly as relevant as the best one and mention
   the question's most specific term.
5. **Citation validation** (`pipeline.py`). A citation must resolve to a passage that was
   actually retrieved, or it is dropped with a warning. An answer left with no valid citation
   is withheld.
6. **Confidence** (`confidence.py`). See below.

## Confidence scoring

The score is a transparent heuristic. It is **not** a calibrated probability and it is not
the model's opinion of itself. Each component is between 0 and 1 and is returned with the
answer.

| Component | Weight | What it measures |
|---|---|---|
| `retrieval_match` | 0.30 | Share of the question's key terms found in the cited passages, weighted so the term naming the condition counts more than words like "treatment" |
| `citation_coverage` | 0.25 | Share of the answer text that carries a citation |
| `corroboration` | 0.20 | Independent source documents cited: one = 0.5, two = 0.8, three or more = 1.0 |
| `evidence_quality` | 0.25 | Source type or study design, discounted by age |

Evidence quality starts from the source type (guideline 1.0, protocol 0.8, research paper
0.75, other 0.5) or, when a study design is declared, from that (systematic review 1.0, RCT
0.9, cohort 0.7, case series 0.45, expert opinion 0.4). It is multiplied by a recency
factor: 1.0 up to five years old, falling linearly to 0.6 at fifteen years.

Labels: **high** ≥ 0.75, **moderate** ≥ 0.50, **low** ≥ 0.30, otherwise **very low**.
An abstained answer is always **insufficient evidence** with a score of 0.

In extractive mode `citation_coverage` is dropped (verbatim excerpts are trivially fully
cited), the remaining weights are rescaled to sum to 1, and the score is capped at 0.74,
because no model has checked that the excerpts answer the question.

These weights and thresholds are starting points. Before relying on the labels, run a set of
questions with known answers from your own library and adjust them in `confidence.py`.

## Languages

English and Spanish are supported. Each document is read in its own language, taken from
`language:` in its front matter or detected from its text, and each question is read in the
language it is written in. Text is accent-folded ("presión" = "presion"), then normalized
with that language's rules: English folds plurals; Spanish uses a light stemmer for plurals,
gender and the infinitive ending ("antibióticos" = "antibiótico", "controlar" = "controle").
Spanish clinical abbreviations are spelled out at query time (`HTA`, `PA`, `PAM`, `DM2`,
`ERC`, `IC`, `EPOC`, `ATB`, `IECA`, ...). An abbreviation the library itself uses counts as
one idea, matched by either its short or its long form. Claude answers in the question's language, and the
no-evidence message and the disclaimer follow it.

Measured offline (extractive mode) with
[rag-evaluation-dashboard](https://github.com/piterramon33/rag-evaluation-dashboard) on the
Spanish demo library and its 38-question golden set (`eval/golden_set_es.jsonl`), before and
after Spanish support:

| Spanish golden set | Before | After |
|---|---|---|
| Answerable questions answered | 59.4% | **84.4%** |
| Questions passed (gold passage + key facts) | 50.0% | **73.7%** |
| Key facts stated | 42.2% | **70.3%** |
| Abstention accuracy | 65.8% | **86.8%** |
| Abbreviation questions passed | 16.7% | **100.0%** |
| Unanswerable questions refused | 100.0% | 100.0% |
| Recall @5 | 93.8% | 93.8% |
| Recall @3 | 89.1% | 85.9% |

On that project's English golden set (81 questions), questions passed went from 64.2% to
65.4% and out-of-scope questions refused from 60% to 70%; retrieval is unchanged (recall@5
92.3%, MRR 83.0%) and no question that passed before fails now. Both sets are small and were
written alongside the demo documents, so read the numbers as a regression check, not as
accuracy on real clinical questions.

The cost is a stricter offline mode: two English questions and one Spanish question that are
covered by the library are now refused because at least half of their wording appears nowhere
in it. All three were previously answered with sentences that did not answer them. One
Spanish question still regresses: asked which diabetes drugs risk hypoglycaemia, extractive
mode quotes a related sentence that does not name them.

To reproduce, clone rag-evaluation-dashboard beside this repository. Do not `pip install` it
in the same environment: it bundles its own copy of `medrag`. Put this repository's `src`
first on the path instead (on Windows, separate the two with `;`):

```bash
export PYTHONPATH=src:../rag-evaluation-dashboard/src
python -m rageval.cli validate --golden eval/golden_set_es.jsonl --corpus data/sample_corpus_es
python -m rageval.cli run --golden eval/golden_set_es.jsonl --set corpus=data/sample_corpus_es
```

## Adding your own documents

Put files in a folder and run `medrag ingest <folder>`. Markdown and text files can open
with front matter:

```markdown
---
title: Management of Community-Acquired Pneumonia
doc_type: guideline            # guideline | research_paper | protocol
organization: Your Hospital
year: 2025
evidence_level: rct            # optional, for research papers
url: https://intranet.example/cap
language: en                   # optional: en | es, detected from the text when left out
---

# Management of Community-Acquired Pneumonia
...
```

For a PDF, put the same `key: value` lines in a sidecar file named `<file>.pdf.meta`.
Without metadata, the source type is inferred from a parent folder name (`guidelines/`,
`papers/`, `protocols/`) or a word in the file name. Scanned PDFs need OCR first; only
embedded text is read.

Re-ingesting a file replaces its earlier version. `medrag ingest <folder> --rebuild` starts
from an empty index. `medrag docs` lists what is indexed.

Check the licence of anything you index. Most published guidelines are copyrighted, which is
why this repository ships synthetic documents only.

## HTTP API

```bash
curl -s http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "First-line drug treatment for hypertension?", "doc_types": ["guideline"], "min_year": 2020}'
```

| Endpoint | Purpose |
|---|---|
| `POST /query` | Ask a question. Body: `question`, optional `top_k`, `doc_types`, `min_year` |
| `GET /documents` | List indexed sources |
| `GET /health` | Index size and active generator |
| `GET /` | Web UI |

The response contains `statements` (text plus citation numbers), `citations` (source, section,
page, supporting quotes), `confidence` (score, label, components, rationale), `abstained`,
`warnings` and the `retrieved` passages.

The server has **no authentication** and binds to `127.0.0.1` by default. Put it behind your
organization's access controls before exposing it to a network.

## Python API

```python
from medrag import CorpusIndex, MedicalRAG, ClaudeGenerator

index = CorpusIndex()
index.ingest("data/sample_corpus")

rag = MedicalRAG(index, ClaudeGenerator())          # or MedicalRAG(index) for offline mode
answer = rag.ask("What is the blood pressure target for most adults?", min_year=2020)

print(answer.text())                                 # prose with [n] markers
print(answer.confidence.label, answer.confidence.score)
for citation in answer.citations:
    print(citation.number, citation.title, citation.section, citation.quotes)
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Enables Claude synthesis |
| `MEDRAG_GENERATOR` | `auto` | `auto`, `claude` or `extractive` |
| `MEDRAG_MODEL` | `claude-opus-5-5` | Claude model id |
| `MEDRAG_EFFORT` | `high` | Reasoning effort: `low` to `max` |
| `MEDRAG_FALLBACKS` | `on` | Retry on the model's default fallback if a safety filter declines |
| `MEDRAG_EMBEDDER` | `none` | `fastembed` adds local dense retrieval (`pip install "medrag[dense]"`) |
| `MEDRAG_INDEX` | `.medrag/index.json` | Index file used by `medrag serve` |

If the Claude API call fails, the answer falls back to verbatim excerpts and says so in
`warnings`.

## Privacy

- In extractive mode nothing leaves the machine.
- With Claude enabled, the question and the retrieved passages are sent to the Anthropic API.
  **Do not put patient-identifiable information in questions** unless your agreement with
  the provider covers it.
- Question text is not logged. Questions travel in the POST body, which the server's access
  log does not record.
- Dense embeddings, when enabled, are computed locally.

## Limitations

- **Lexical retrieval misses paraphrase.** BM25 matches words, not meaning: "septic" does not
  match "sepsis". Enable dense retrieval to narrow that gap.
- **The dense adapter is not covered by the tests.** Rank fusion and embedding caching are
  tested with a stand-in embedder; the `fastembed` adapter itself has not been run in this
  repository's test suite.
- **The Claude path is tested against a fake client.** Request shape, citation parsing,
  refusals and error handling are unit-tested, but the suite makes no live API calls.
- **Confidence is uncalibrated.** See above.
- **No conflict detection.** Disagreement between sources is left to the model to report; the
  score does not measure it.
- **English and Spanish only**, and lexical search does not cross languages: a Spanish
  question matches Spanish documents. The Spanish stemmer is light (plurals, gender, the
  infinitive ending), and both abbreviation lists in `text.py` are short. Confidence
  rationale, warnings and the web UI are still in English; the answer text, the
  no-evidence message and the disclaimer follow the question's language.
- **Single process, in-memory search.** Suitable for a departmental library of thousands of
  passages, not millions.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
