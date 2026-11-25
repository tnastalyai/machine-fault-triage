import json
from pathlib import Path
from typing import Any

import pytest

from machine_fault_triage import TriageResult
from machine_fault_triage.cli import main
from machine_fault_triage.models import RESULT_SCHEMA_VERSION
from machine_fault_triage.schema import result_schema, result_schema_json

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"


def test_committed_schema_matches_the_result_model() -> None:
    committed = SCHEMAS / f"triage-result.v{RESULT_SCHEMA_VERSION}.json"

    assert committed.read_text(encoding="utf-8") == result_schema_json()


def test_schema_and_every_new_result_name_the_same_version() -> None:
    result = TriageResult(status="failed", summary="Cut off.", evidence_level="none", language="en")

    assert result_schema()["x-schema-version"] == result.schema_version == RESULT_SCHEMA_VERSION
    assert json.loads(result.model_dump_json())["schema_version"] == RESULT_SCHEMA_VERSION


def test_enum_that_only_repeats_a_constant_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    generated = {
        "properties": {
            "type": {"const": "document", "enum": ["document"], "type": "string"},
            "kind": {"const": "a", "enum": ["a", "b"]},
        },
        "required": ["type"],
    }

    def fake_schema(**_: Any) -> dict[str, Any]:  # noqa: ANN401
        return generated

    monkeypatch.setattr(TriageResult, "model_json_schema", fake_schema)

    assert result_schema()["properties"] == {
        "type": {"const": "document", "type": "string"},
        "kind": {"const": "a", "enum": ["a", "b"]},
    }


def test_schema_command_prints_the_schema(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["schema"])

    assert exit_code == 0
    assert capsys.readouterr().out == result_schema_json()
