# machine-fault-triage

Evidence-grounded fault triage for field service: heat pumps, HVAC, agricultural machinery.

Given a fault report, the device's manuals and its service history, the library returns a structured hint for the technician: probable causes, checks to run, the likely fix and parts to bring. Every cause points to a verified quote from a manual page or to a past service record. When the evidence is missing, the result says so instead of guessing.

> **Status: pre-alpha.** What exists: a one-call pipeline with citation verification, PDF loading, keyword and hybrid page selection, an evaluation harness, and adapters for Claude and OpenAI. No results are published yet, because the seed cases were written with the help of a model.

## Why

A technician usually learns what is wrong only after arriving on site, although the error code, the manual page that explains it and last spring's identical repair already exist. Generating a plausible answer from them is easy. Knowing when the answer is supported is the hard part, and the design is built around it:

- **Grounded or flagged.** The model answers in a draft schema that has no `verified` field. The library checks every quote against the cited page, as whole words and at least three of them (a longer quote found on another page of the same document is moved there and says so), and every service record against the supplied history. A cause without verified evidence drops to low confidence, and numbers in the answer that occur nowhere in the evidence are listed in `unsupported_figures` ([ADR 0001](docs/adr/0001-verify-citations-outside-the-model.md)).
- **Abstention is a result.** `not_enough_data` with questions for the customer is a first-class outcome.
- **Bounded and explained.** Inputs and the answer schema have size limits, an answer that breaks the schema is asked for again once, and a failed run names the fields that broke it.
- **Untrusted input stays data.** Fault reports, document text and what was read from the customer's photos reach the model only as `UntrustedBlock` values, apart from the instructions.
- **Bring your own model and storage.** `StructuredModel`, `Embedder`, `PhotoReader`, `OcrEngine`, `DocumentProvider` and `HistoryProvider` are `typing.Protocol` interfaces. The core depends on no provider SDK.

## Architecture

One call, `run_triage`, runs a fixed pipeline. Everything that touches the outside world sits behind a port, so the core has no provider SDK, no database and no network code.

```mermaid
flowchart LR
    report([Fault report]) --> scope
    subgraph core [Core: run_triage]
        direction LR
        scope[Collect evidence<br/>for tenant and device] --> select[Select pages]
        select --> ask[Ask the model<br/>versioned prompt, draft schema]
        ask --> verify[Verify in code<br/>quotes, records, numbers]
    end
    verify --> result([TriageResult<br/>causes with verified citations,<br/>or not_enough_data])

    docs[(DocumentProvider<br/>FolderLibrary, your store)] -.-> scope
    history[(HistoryProvider<br/>your service records)] -.-> scope
    selector[PageSelector<br/>keyword or hybrid] -.-> select
    embedder[Embedder<br/>OpenAI, cached locally] -.-> selector
    model[StructuredModel<br/>Claude, OpenAI, FakeModel] -.-> ask
```

| Step | What happens | Where |
| --- | --- | --- |
| Collect | Documents and service records of one tenant and device; superseded editions are left out | `ports.py`, `folder.py`, `pdf.py` |
| Select | Optional: keep the pages that match the report by wording (BM25) or also by meaning | `selection.py`, `embeddings.py` |
| Ask | Instructions and untrusted evidence go to the model separately; the answer is a draft with no `verified` field | `prompts.py`, `adapters/` |
| Verify | Quotes are checked against the pages sent, records against the history, numbers against the evidence | `grounding.py`, `pipeline.py` |
| Measure | The same pipeline runs over a dataset; metrics are computed in code | `evals/` |

[docs/architecture.md](docs/architecture.md) follows one report call by call, with what goes into each step, what comes out and what can go wrong, and shows how manuals are read and how a change is evaluated.

## Quickstart

Runs offline: `FakeModel` returns a scripted draft, and the library verifies it.

```python
from machine_fault_triage import Document, FaultReport, Page, ServiceRecord, run_triage
from machine_fault_triage.drafts import (
    DraftCause,
    DraftDocumentCitation,
    DraftHistoryCitation,
    DraftTriage,
)
from machine_fault_triage.models import Confidence
from machine_fault_triage.testing import FakeModel

manual = Document(
    id="service-manual",
    title="AquaHeat 12 service manual",
    pages=(Page(number=77, text="7.3 Error codes\nE7: flow sensor open or short circuit"),),
)


class Evidence:
    def documents_for(self, *, tenant_id: str, device_id: str) -> list[Document]:
        return [manual]

    def records_for(self, *, tenant_id: str, device_id: str) -> list[ServiceRecord]:
        return []


model = FakeModel(
    [
        DraftTriage(
            summary="E7 points to the flow sensor.",
            enough_evidence=True,
            causes=(
                DraftCause(
                    title="Flow sensor fault",
                    confidence=Confidence.HIGH,
                    why="The manual maps E7 to the flow sensor.",
                    citations=(
                        DraftDocumentCitation(
                            document_id="service-manual",
                            page=77,
                            quote="E7: flow sensor open or short circuit",
                        ),
                        DraftHistoryCitation(record_id="order-404"),
                    ),
                ),
            ),
        )
    ]
)

result = run_triage(
    FaultReport(description="Display shows E7, no heating.", language="en"),
    tenant_id="acme",
    device_id="heat-pump-17",
    model=model,
    documents=Evidence(),
    history=Evidence(),
)

citation = result.causes[0].citations[0]
print(result.evidence_level, citation.document_title, citation.page, citation.verified)
```

```text
manual AquaHeat 12 service manual 77 True
```

The quote is on page 77, so the citation is verified. The cited service record `order-404` was never supplied, so that citation is dropped. `machine_fault_triage.render.render_text(result)` lays a result out as plain text for the technician, and `result.report_facts` holds the customer's report without the noise.

## Usage and cost

Every result says what the run spent, so the calling application can log it per tenant and device and price it at its own rates. Budgets, alerts and dashboards belong to that application, not to the library.

```python
usage = result.usage
if usage is not None:
    print(usage.input_tokens, usage.cached_input_tokens, usage.output_tokens)
print(result.embedding_tokens, result.photo_usage)
```

```text
0 None
```

`usage` is `None` when the model adapter reports no tokens, as `FakeModel` does here. It is set for refused and truncated calls too, which are billed, and totals every attempt when an answer was asked for again (`result.attempts`). `cached_input_tokens` is the part of the input that the provider read from its prompt cache. `embedding_tokens` counts the fault report and the pages embedded for the first time; pages in the vector cache cost nothing. `photo_usage` holds the tokens of reading the photos of the report, kept apart because the reader can be another model at another price; `rerank_usage` does the same for a model that reordered the candidate pages.

## Storing results

A result serializes to JSON with `result.model_dump_json()` and loads back with `TriageResult.model_validate_json()`. Its shape is versioned: `schema_version` names the version a result was built with, and [`schemas/`](schemas) holds the JSON Schema of each version, so that an application in another language can generate its types and validate what it stores. `machine-fault-triage schema` prints the current one. A change that could break a reader of stored results raises the version and adds a new file; old files stay.

What an application usually needs from a result:

- **Citations.** A document citation names the document id, its title and `page`, the position of the page in the file counted from 1, so it can open the file at that page. A citation of a document or service record that was not supplied is dropped. A citation of a supplied page whose quote is not on it is kept with `verified` false; show only verified citations as sources.
- **No answer.** `status` is `refused` or `failed`, and `failure_kind` says why: `refused`, `truncated` or `invalid_answer`. `not_enough_data` is an answer, with `missing` and `questions_for_customer`.
- **Refused requests.** `run_triage` raises `InvalidRequestError` for arguments it cannot use. Its subclasses `ReportTooLargeError`, `EvidenceTooLargeError` and `PhotosRejectedError` mark the cases a caller may want to handle on its own, and `ModelCallError` means the provider could not be reached. All derive from `TriageError`.

## Evaluation

Changes to prompts, models or page selection are judged on a dataset, with metrics computed in code: answering or abstaining as the evidence allows, the expected top cause, the expected page sent and cited, retrieval on its own (recall, precision, reciprocal rank, NDCG), the share of citations that verify, resistance to prompt injection, and safety warnings ([ADR 0002](docs/adr/0002-score-evaluations-in-code.md)). Prompts are versioned and old versions stay runnable ([docs/prompts.md](docs/prompts.md)).

```bash
uv sync --all-extras
uv run machine-fault-triage eval run --dataset datasets/seed \
    --model machine_fault_triage.adapters.claude:ClaudeModel \
    --option model=claude-sonnet-5-5 --repeats 3 --out runs/sonnet.json
uv run machine-fault-triage eval compare runs/baseline.json runs/sonnet.json
```

`--model` takes any `module:callable` that returns a `StructuredModel`; the `anthropic` and `openai` extras ship adapters that read credentials from the environment and call paid APIs. `--pages N` sends only the best-matching pages, by wording or, with `--embedder`, also by meaning; `--reranker MODULE:CALLABLE` reorders `--candidates N` pages of that selection with a model and keeps the best; `--prompt N` runs an older prompt; `--price`, `--cached-price` and `--embedding-price` add cost to the report. [`datasets/seed`](datasets/seed) holds two fictional devices and thirty-three cases, three of them prompt-injection attempts: a first signal, too small to rank models that are close.

## Limitations

- Verification proves that a quote exists on the page, not that it supports the cause. `eval judge` asks a model for that opinion in evaluation only; a triage result carries no such check.
- `evidence_limit` and `report_limit` count characters, not tokens. The default of the first suits models with a large context window; set both for the models in use.
- A report needs some text even when its photos say everything. A photo is read by a model, and nothing checks the reading: a misread code leads to verified quotes for the wrong code. `TriageResult.photo_readings` returns what was read so that a person can compare it with the photo. Photos are sent to the provider as given, metadata included; strip it first if that matters. The reader has been tried on synthetic images only, not on real photos of displays.
- `device_model` is passed to the model as evidence. Whether the answer kept to that model's row of a table is measured in evaluation (`right_model`), not verified in code, and page selection does not use the model name.
- Checks, fixes and parts are free text. Only their numbers are compared with the evidence.
- Quotes must be literal; a two-word table cell does not verify, nor does a sentence the model repaired after recognition had mixed its lines with another column's.
- Top-cause accuracy is a keyword match, a proxy that a judging model will later complement.
- `KeywordPageSelector` is lexical: a report in another language than the manual, or in other words, can miss the right page. `HybridPageSelector` also matches by meaning, at the price of an embedding call per report, and still misses pages. `RerankingPageSelector` reorders the candidates of either with a model, which costs one call per report of roughly the size of the candidates and some seconds of latency; it can only reorder, so a page the first selection missed stays missed. `ModelReranker` reads the first 2,000 characters of each page (`passage_limit`), so a match further down a long page is not seen. It has been tried on one real manual only, on page selection alone, not on the answers given from the pages it kept.
- An evaluation run ranks the pages a second time for the retrieval metrics; the embedding tokens of that second pass are not counted. With a reranker the second pass reuses the first ranking, except when every page fits within the limit: then the selection makes no call, and the ranking for the metrics makes a reranking call whose tokens are not counted. The first triage after a new manual pays for embedding its pages, because `library sync` does not embed.
- The Claude adapter does not use prompt caching yet, so its `cached_input_tokens` is zero in practice.
- The unit of evidence is the page. Ranking by smaller pieces (`--chunk-size`, the `chunking` extra) is optional and off by default: on the one real manual it was tried on, it changed the retrieval metrics by no more than the noise between cases.
- Pictures are not read. A page that explains icons or symbols keeps only its captions; a sync notes pages with five or more icon-sized embedded pictures, and misses those drawn as vector shapes.
- `FolderLibrary` is the only ready-made document source. It syncs on request, not on a schedule, and has no access control beyond the tenant and device folders.
- A PDF page without a text layer is left out unless an `OcrEngine` is given (`FolderLibrary(..., ocr=...)`, `library sync --ocr`, the `ocr` extra); a page with any text layer, however poor, is never recognised. Recognised text is weaker evidence. A misread character cannot be detected, because the model quotes what was recognised, so each such citation is marked `source="ocr"`. `RapidOcrEngine` reads two columns of running text column by column; table cells and nested layouts come back with their lines mixed, and quotes from them often fail. On the one manual tried, 176 pages turned into images, 46 % of the citations verified against 92 % on its text layer (nine cases, standard error 0.16), although the expected page was sent in every case; the column rule was shaped on that same manual, and no real scan has been tried.

## Roadmap

1. Hand-written cases and a first published baseline: accuracy, cost and latency
2. The judging model validated against human labels, and extended to the top cause
3. Tool-using agent variant, compared against the fixed pipeline
4. Postgres adapter and full evaluation report

## Development

```bash
uv sync --all-extras
uv run ruff format --check && uv run ruff check && uv run mypy && uv run pytest --cov
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions. Licensed under [Apache-2.0](LICENSE).
