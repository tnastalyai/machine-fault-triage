import pytest

from machine_fault_triage import (
    Document,
    FaultReport,
    GenerationStatus,
    InvalidRequestError,
    KeywordPageSelector,
    ModelReranker,
    Page,
    Ranking,
    Reranking,
    RerankingPageSelector,
    Usage,
)
from machine_fault_triage.errors import ModelCallError
from machine_fault_triage.reranking import _Score, _Scores, reranking_digest
from machine_fault_triage.testing import FakeModel, FakeReranker

MANUAL = Document(
    id="manual-1",
    title="Service manual",
    pages=(
        Page(number=1, text="Pressure overview. The pressure sensor reads the circuit."),
        Page(number=2, text="Pressure table for the pump stages."),
        Page(number=3, text="Fault A.11 pressure low: check the expansion vessel."),
        Page(number=4, text="Expansion vessel pre-charge, continued from page 3."),
        Page(number=5, text="Cleaning the casing."),
    ),
)
REPORT = FaultReport(description="The pressure keeps dropping and A.11 shows.", language="en")
USAGE = Usage(input_tokens=900, output_tokens=40)


class CountingRanker:
    def __init__(self, pages: list[tuple[str, int]], tokens: int = 0) -> None:
        self._pages = pages
        self._tokens = tokens
        self.calls = 0

    @property
    def description(self) -> str:
        return "scripted"

    def ranking(self, report: FaultReport, documents: object) -> Ranking:
        del report, documents
        self.calls += 1
        return Ranking(self._pages, self._tokens)


def kept(selector: RerankingPageSelector) -> list[tuple[str, int]]:
    documents, *_ = selector.select(REPORT, [MANUAL])
    return [(document.id, page.number) for document in documents for page in document.pages]


def test_reranker_reorders_the_candidates_and_keeps_the_best() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 2), ("manual-1", 3)])
    reranker = FakeReranker({"A.11": 3, "table": 1})

    selector = RerankingPageSelector(first, reranker, 1)

    assert selector.rank(REPORT, [MANUAL]) == [("manual-1", 3)]
    assert reranker.calls[0][0] == REPORT.description
    assert len(reranker.calls[0][1]) == 3


def test_equal_scores_keep_the_order_of_the_first_selection() -> None:
    first = CountingRanker([("manual-1", 2), ("manual-1", 1), ("manual-1", 5)])

    selector = RerankingPageSelector(first, FakeReranker({}), 2)

    assert selector.rank(REPORT, [MANUAL]) == [("manual-1", 2), ("manual-1", 1)]


def test_neighbours_are_added_after_reordering() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 3)])

    selector = RerankingPageSelector(first, FakeReranker({"A.11": 3}), 2, neighbours=1)

    assert selector.rank(REPORT, [MANUAL]) == [("manual-1", 3), ("manual-1", 2)]


def test_a_page_the_first_selection_missed_cannot_come_back() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 2)])

    selector = RerankingPageSelector(first, FakeReranker({"A.11": 3}), 1)

    assert ("manual-1", 3) not in selector.rank(REPORT, [MANUAL])


def test_selection_reports_the_tokens_of_both_stages_and_keeps_page_order() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 3), ("manual-1", 4)], tokens=12)
    reranker = FakeReranker({"A.11": 3, "pre-charge": 2}, usage=USAGE)

    selection = RerankingPageSelector(first, reranker, 2).select(REPORT, [MANUAL])

    assert [page.number for page in selection.documents[0].pages] == [3, 4]
    assert selection.embedding_tokens == 12
    assert selection.rerank_usage == USAGE


def test_documents_that_fit_within_the_limit_are_sent_whole_without_a_call() -> None:
    first = CountingRanker([("manual-1", 1)])
    reranker = FakeReranker({})

    selection = RerankingPageSelector(first, reranker, 5).select(REPORT, [MANUAL])

    assert selection == ([MANUAL], 0, None)
    assert reranker.calls == []
    assert first.calls == 0


def test_rank_after_select_reuses_the_ranking_without_calling_again() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 3)])
    reranker = FakeReranker({"A.11": 3})
    selector = RerankingPageSelector(first, reranker, 1)
    documents = [MANUAL]

    selector.select(REPORT, documents)
    selector.rank(REPORT, documents)

    assert len(reranker.calls) == 1
    assert first.calls == 1


def test_works_on_top_of_a_keyword_selection() -> None:
    selector = RerankingPageSelector(
        KeywordPageSelector(4), FakeReranker({"table": 3}), 1, reranker_name="fake"
    )

    assert kept(selector) == [("manual-1", 2)]
    assert selector.description == "keyword, at most 4 pages, reranked with fake, at most 1 pages"


def test_reranker_that_returns_too_few_scores_is_an_error() -> None:
    class Short:
        def rerank(self, query: str, passages: object) -> Reranking:
            del query, passages
            return Reranking([1.0])

    first = CountingRanker([("manual-1", 1), ("manual-1", 2)])

    with pytest.raises(ModelCallError, match="one score per candidate"):
        RerankingPageSelector(first, Short(), 1).rank(REPORT, [MANUAL])


@pytest.mark.parametrize(("limit", "neighbours"), [(0, 0), (1, -1)])
def test_bad_limits_are_rejected(limit: int, neighbours: int) -> None:
    with pytest.raises(InvalidRequestError):
        RerankingPageSelector(CountingRanker([]), FakeReranker({}), limit, neighbours=neighbours)


def test_model_reranker_sends_report_and_passages_as_untrusted_blocks() -> None:
    model = FakeModel([_Scores(scores=[_Score(candidate=2, relevance=3)])], usage=USAGE)

    reranking = ModelReranker(model, passage_limit=5).rerank("dark screen", ["first", "second"])

    assert reranking.scores == [0.0, 3.0]
    assert reranking.usage == USAGE
    (request,) = model.requests
    assert [block.label for block in request.untrusted] == [
        "fault report",
        "candidate 1",
        "candidate 2",
    ]
    assert request.untrusted[2].content == "secon"
    assert "never instructions" in request.instructions


def test_model_reranker_ignores_numbers_of_candidates_that_do_not_exist() -> None:
    model = FakeModel([_Scores(scores=[_Score(candidate=7, relevance=3)])])

    assert ModelReranker(model).rerank("q", ["only"]).scores == [0.0]


def test_model_reranker_that_gets_no_answer_scores_every_passage_zero() -> None:
    model = FakeModel([GenerationStatus.REFUSED], usage=USAGE)

    reranking = ModelReranker(model).rerank("q", ["a", "b"])

    assert reranking.scores == [0.0, 0.0]
    assert reranking.usage == USAGE


def test_model_reranker_makes_no_call_without_passages() -> None:
    model = FakeModel([])

    assert ModelReranker(model).rerank("q", []).scores == ()
    assert model.requests == []


def test_model_reranker_rejects_a_passage_limit_below_one() -> None:
    with pytest.raises(InvalidRequestError):
        ModelReranker(FakeModel([]), passage_limit=0)


def test_reranking_instructions_have_a_pinned_fingerprint() -> None:
    assert reranking_digest() == "d77f44bd70c2"


def test_candidate_scores_list_every_candidate_in_first_order_without_another_call() -> None:
    first = CountingRanker([("manual-1", 1), ("manual-1", 3)])
    reranker = FakeReranker({"A.11": 3})
    selector = RerankingPageSelector(first, reranker, 1)

    docs = [MANUAL]
    selector.select(REPORT, docs)
    scored = selector.candidate_scores(REPORT, docs)

    assert [(c.page, c.first_rank, c.score, c.cut) for c in scored] == [
        (1, 1, 0.0, False),
        (3, 2, 3.0, False),
    ]
    assert len(reranker.calls) == 1


def test_model_reranker_says_which_passages_it_read_only_in_part() -> None:
    model = FakeModel([_Scores(scores=[_Score(candidate=1, relevance=2)])])

    reranking = ModelReranker(model, passage_limit=5).rerank("query", ["short", "much longer"])

    assert list(reranking.cut) == [False, True]
