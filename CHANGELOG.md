# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `machine_fault_triage.adapters.claude.ClaudePhotoReader`: photos of a fault report read by Claude, one call per photo, so that one provider can serve both the photos and the answer.
- A versioned result schema: `TriageResult.schema_version`, `machine_fault_triage.schema.result_schema`, the `machine-fault-triage schema` command and the committed `schemas/triage-result.v1.json`, so that applications in other languages can generate types for stored results. The README states which citations are kept, dropped or unverified.
- `TriageResult.failure_kind` (`FailureKind`: `refused`, `truncated`, `invalid_answer`) says why a run has no answer, so code can react without reading `failure`. Results stored before it load with `None`.
- `ReportTooLargeError`, `EvidenceTooLargeError` and `PhotosRejectedError`, subclasses of `InvalidRequestError`, tell apart the refusals a caller may want to handle: a report or evidence over its limit, and photos that cannot be read. The error classes are exported from the package.
- `load_pdf` takes the content of a PDF as `bytes` as well as a path, so a downloaded file can be read without writing it to disk. Errors then name the document id.
- Photos in a fault report: `FaultReport.photos` takes several `Photo` values, and `run_triage(..., photo_reader=...)` has them read before pages are selected, so a code that is only on a photo of the display can find its page. What was read reaches the model as untrusted evidence, and `TriageResult.photo_readings` and `photo_usage` return it with its cost. `photo_limit` and `photo_size_limit` bound the photos, and a report with photos and no reader is refused. `PhotoReader` is the port, `machine_fault_triage.adapters.openai.OpenAIPhotoReader` reads each photo in a call of its own, and `machine_fault_triage.testing.FakePhotoReader` is the scripted stand-in. Evaluation runs do not read photos yet.
- `run_triage(..., device_model=...)`: the model and variant of the device reach the model as evidence, so that an answer can keep to the values a page gives for that model. Evaluation cases take `device_model` and `expect.other_models`, scored by the new `right_model` metric, and the seed dataset gains two data sheets and eight paired cases that differ only in the model, half of them on a table with the models in the header.
- An answer that breaks the schema or is cut off is asked for again, once by default (`run_triage(..., retries=N)`, `eval run --retries N`). The reason goes to the model as untrusted data next to one fixed sentence of instructions. `TriageResult.attempts` counts the model calls, `usage` totals them, and an evaluation summary says how many runs asked again. A refusal is final.
- Bounds on what goes in and comes out of the model. A fault report must not be blank, a document cannot hold two pages with the same number, and `run_triage` refuses evidence in which two documents or two service records share an id. `report_limit` refuses a fault report longer than 20,000 characters unless the caller raises it (`eval run --report-limit N`). `evidence_limit` refuses a request too large for the model before it is paid for; an evaluation run checks every case up front. The answer schema caps every text and list, so a runaway answer is rejected.
- `Generation.detail` and `TriageResult.failure`: a run that failed because the answer broke the schema names the fields that broke it, without the values, field names or types the model made up.
- Token usage on every result: `TriageResult.usage` holds the tokens of the model call, also for a refused or truncated one, and `TriageResult.embedding_tokens` those that page selection spent. `Usage.cached_input_tokens` separates input read from the provider's prompt cache. Embedders and page selectors return the tokens they spent with their values (`Embeddings`, `Selection`). Evaluation reports total and price them with `--cached-price` and `--embedding-price`.

- Evaluation harness: a TOML case format, metrics computed in code, repeated runs with a per-metric summary, and a paired comparison of two runs.
- `machine-fault-triage eval run` and `eval compare` commands.
- `Usage` on `Generation`: adapters report the tokens of each call, and an evaluation report totals them, times every run and prices them with `--price`.
- A seed dataset with two fictional devices and twenty-six cases, including prompt-injection attempts and reports that describe two problems at once.
- `every_problem_answered` and `uncovered_left_open` metrics: a case can list several problems, each needing a cause of its own, and name a reported problem that the evidence does not cover and that must be left open instead of guessed.
- Fault codes are matched however they are typed: `A11`, `a11` and `A-11` find a page that prints `A.11`.
- `machine_fault_triage.adapters.claude.ClaudeModel`, installed with the `anthropic` extra.
- `machine_fault_triage.adapters.openai.OpenAIModel`, installed with the `openai` extra.
- Versioned prompt ([docs/prompts.md](docs/prompts.md)): every version of the instructions is kept, immutable, with a fingerprint pinned by a test. `run_triage(..., prompt_version=N)` and `eval run --prompt N` run an older version. Evaluation reports record the version and fingerprint, and a comparison says when two runs used different prompts or sent different pages. Version 3 defines the confidence levels and says when to abstain.
- `machine_fault_triage.pdf.load_pdf`, installed with the `pdf` extra: reads the text layer of a PDF into a `Document` and rejoins words broken across lines.
- `PageSelector` port and `KeywordPageSelector`: `run_triage(..., pages=...)` and `eval run --pages N` send only the pages that best match the report, and verify quotes against those pages only.
- `Embedder` port, `HybridPageSelector`, `CachedEmbedder` and `machine_fault_triage.adapters.openai.OpenAIEmbedder`: pages are also matched by meaning, so a report in other words or another language than the manual can find its page. Page vectors are kept in a local SQLite file; fault reports are never stored. `eval run` takes `--embedder`, `--embedder-option`, `--embedding-cache` and `--neighbours`, and the report records how pages were selected.
- `Document.supersedes`: an older edition is left out when its replacement is supplied too, so an outdated value cannot be quoted and verified.
- `machine_fault_triage.folder.FolderLibrary` and `machine-fault-triage library sync`: PDF manuals kept as `TENANT/DEVICE/NAME.pdf` are read into a local registry. A sync reads only new and changed files, drops removed ones, reports files it could not read and why, notes what may limit the answers from a file (pages without text, very long pages, a thin text layer), and can delete the stored vectors of pages that no manual holds any more.
- Retrieval metrics in evaluation reports, computed from the order in which a selector ranked the pages it kept: `retrieval_recall`, `retrieval_precision`, `reciprocal_rank` and `retrieval_ndcg`. Selectors expose that order through `rank`.
- `TextSplitter` port and `machine_fault_triage.adapters.chonkie.ChonkieSplitter`, installed with the `chunking` extra: pages can be ranked by their pieces, recursive or fixed with overlap, while whole pages are still sent and cited. `eval run` takes `--chunk-size` and `--chunk-overlap`. Off by default.
- `machine_fault_triage.testing.FakeEmbedder`, a scripted embedder for tests.
- Stricter citation verification: a quote must be at least three words long and match whole words, so a fragment cut out of a longer number no longer verifies.
- `TriageResult.unsupported_figures`: numbers in the answer that occur nowhere in what the model was shown. `TriageResult.prompt_version` records the prompt behind each answer.
- `expected_page_sent` metric: tells a page that page selection never sent apart from a page the model ignored.
- `run_triage`: a baseline run that puts all supplied evidence into one model call and verifies the answer.
- Citation verification: document quotes are checked against the cited page, history citations against the supplied records. Unsupported causes are reduced to low confidence.
- Ports for plugging in a model, a document source and service history: `StructuredModel`, `DocumentProvider`, `HistoryProvider`.
- Untrusted text is passed to the model separately from instructions.
- `machine_fault_triage.testing.FakeModel`, a scripted model for tests and offline examples.
- Result models: status, evidence level, causes with document and history citations, error code, parts, safety warnings and questions for the customer.
