from datetime import date

import pytest
from pydantic import ValidationError

from machine_fault_triage import (
    Cause,
    Confidence,
    DocumentCitation,
    EvidenceLevel,
    FailureKind,
    HistoryCitation,
    HistoryScope,
    TriageResult,
    TriageStatus,
)


def verified_quote() -> DocumentCitation:
    return DocumentCitation(
        document_id="manual-1",
        document_title="Service manual",
        page=77,
        quote="E7: flow sensor",
        verified=True,
    )


def unverified_quote() -> DocumentCitation:
    return DocumentCitation(
        document_id="manual-1", document_title="Service manual", page=77, quote="E7: flow sensor"
    )


def service_record() -> HistoryCitation:
    return HistoryCitation(
        record_id="order-9",
        recorded_on=date(2026, 3, 11),
        scope=HistoryScope.DEVICE,
        verified=True,
    )


def grounded_cause() -> Cause:
    return Cause(
        title="Flow sensor fault",
        confidence=Confidence.HIGH,
        why="The manual maps E7 to the flow sensor.",
        citations=(verified_quote(),),
    )


def test_cause_backed_by_a_verified_quote_is_grounded() -> None:
    assert grounded_cause().is_grounded


def test_cause_backed_by_a_verified_service_record_is_grounded() -> None:
    cause = Cause(
        title="Flow sensor fault",
        confidence=Confidence.MEDIUM,
        why="The same fault was repaired before.",
        citations=(service_record(),),
    )

    assert cause.is_grounded


def test_cause_with_only_an_unverified_quote_is_not_grounded() -> None:
    cause = Cause(
        title="Flow sensor fault",
        confidence=Confidence.LOW,
        why="Quoted text could not be found in the manual.",
        citations=(unverified_quote(),),
    )

    assert not cause.is_grounded


@pytest.mark.parametrize("confidence", [Confidence.HIGH, Confidence.MEDIUM])
def test_ungrounded_cause_cannot_claim_more_than_low_confidence(confidence: Confidence) -> None:
    with pytest.raises(ValidationError, match="must have low confidence"):
        Cause(title="Guess", confidence=confidence, why="General knowledge only.")


def test_ok_result_requires_a_cause() -> None:
    with pytest.raises(ValidationError, match="at least one cause"):
        TriageResult(
            status=TriageStatus.OK,
            summary="Nothing found.",
            evidence_level=EvidenceLevel.MANUAL,
            language="en",
        )


@pytest.mark.parametrize(
    "status", [TriageStatus.NOT_ENOUGH_DATA, TriageStatus.REFUSED, TriageStatus.FAILED]
)
def test_result_without_ok_status_carries_no_causes(status: TriageStatus) -> None:
    with pytest.raises(ValidationError, match="only an ok result"):
        TriageResult(
            status=status,
            summary="No diagnosis.",
            evidence_level=EvidenceLevel.MANUAL,
            language="en",
            causes=(grounded_cause(),),
        )


@pytest.mark.parametrize("status", [TriageStatus.OK, TriageStatus.NOT_ENOUGH_DATA])
def test_only_a_result_without_an_answer_has_a_failure_kind(status: TriageStatus) -> None:
    causes = (grounded_cause(),) if status is TriageStatus.OK else ()

    with pytest.raises(ValidationError, match="only a refused or failed result"):
        TriageResult(
            status=status,
            summary="Flow sensor.",
            evidence_level=EvidenceLevel.MANUAL if causes else EvidenceLevel.NONE,
            language="en",
            causes=causes,
            failure_kind=FailureKind.TRUNCATED,
        )


def test_stored_failed_result_without_a_failure_kind_still_loads() -> None:
    stored = (
        '{"status": "failed", "summary": "Cut off.", "evidence_level": "none", "language": "en"}'
    )

    assert TriageResult.model_validate_json(stored).failure_kind is None


def test_result_with_causes_states_its_evidence_level() -> None:
    with pytest.raises(ValidationError, match="must state its evidence level"):
        TriageResult(
            status=TriageStatus.OK,
            summary="Flow sensor.",
            evidence_level=EvidenceLevel.NONE,
            language="en",
            causes=(grounded_cause(),),
        )


def test_document_source_names_the_document_page_and_quote() -> None:
    source = verified_quote()

    assert (source.document_title, source.page, source.quote) == (
        "Service manual",
        77,
        "E7: flow sensor",
    )


def test_not_enough_data_result_lists_what_is_missing() -> None:
    result = TriageResult(
        status=TriageStatus.NOT_ENOUGH_DATA,
        summary="No manual and no service history for this device.",
        evidence_level=EvidenceLevel.NONE,
        language="en",
        questions_for_customer=("Which code does the display show?",),
        missing=("manual",),
    )

    assert result.causes == ()
    assert result.missing == ("manual",)


def test_result_round_trips_through_json() -> None:
    result = TriageResult(
        status=TriageStatus.OK,
        summary="Flow sensor fault is the most likely cause.",
        evidence_level=EvidenceLevel.MANUAL,
        language="en",
        causes=(
            Cause(
                title="Flow sensor fault",
                confidence=Confidence.HIGH,
                why="Manual and history agree.",
                citations=(verified_quote(), service_record()),
            ),
        ),
    )

    assert TriageResult.model_validate_json(result.model_dump_json()) == result


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        DocumentCitation.model_validate(
            {
                "document_id": "manual-1",
                "document_title": "Service manual",
                "page": 1,
                "quote": "text",
                "url": "https://example.test",
            }
        )


def test_result_is_immutable() -> None:
    cause = grounded_cause()

    with pytest.raises(ValidationError):
        cause.title = "Changed"  # type: ignore[misc]
