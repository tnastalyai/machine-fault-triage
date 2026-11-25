"""The JSON Schema of ``TriageResult``, for applications that store or read results."""

import json

from pydantic import JsonValue

from machine_fault_triage.models import RESULT_SCHEMA_VERSION, TriageResult


def result_schema() -> dict[str, JsonValue]:
    """Return the JSON Schema of a serialized ``TriageResult``.

    The schema names its version in ``x-schema-version``, the value that
    ``TriageResult.schema_version`` carries. It is the same for every
    supported version of pydantic, so it can be committed and compared.
    """
    generated = TriageResult.model_json_schema(mode="serialization")
    schema = {key: _without_redundant_enums(value) for key, value in generated.items()}
    schema["x-schema-version"] = RESULT_SCHEMA_VERSION
    return schema


def result_schema_json() -> str:
    """Return ``result_schema()`` as indented JSON with sorted keys and a final newline."""
    return json.dumps(result_schema(), indent=2, sort_keys=True) + "\n"


def _without_redundant_enums(node: JsonValue) -> JsonValue:
    if isinstance(node, list):
        return [_without_redundant_enums(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned = {key: _without_redundant_enums(value) for key, value in node.items()}
    if "const" in cleaned and cleaned.get("enum") == [cleaned["const"]]:
        del cleaned["enum"]
    return cleaned
