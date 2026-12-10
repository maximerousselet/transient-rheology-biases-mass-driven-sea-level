"""
Freezes single-sample elastic ALNA associations without launching or changing the producer.
"""

import hashlib
import json
from pathlib import Path

from .contracts import InputProvenance, ModelSelection, ResponseSource
from .response_io import REFERENCE_FRAME, json_mapping, read_pinned_json, validate_elastic_flags

__all__ = ["prepare_elastic_selection"]


def prepare_elastic_selection(
    model: InputProvenance, period_table: Path, association_evidence: str
) -> ModelSelection:
    """
    Writes a new explicit one-year period table for the declared ALNA elastic-test producer.
    """

    if not association_evidence.strip():

        raise ValueError("Elastic association requires producer evidence.")

    content = json_mapping(read_pinned_json(model))
    validate_elastic_flags(content, True)
    degrees = json_mapping(json_mapping(content.get("love_numbers")).get("real"))
    periods = {degree: [1.0] for degree in degrees}
    serialized = json.dumps(periods, sort_keys=True, indent=2) + "\n"

    with period_table.open("x", encoding="utf-8") as stream:

        stream.write(serialized)

    source = InputProvenance(
        period_table.resolve(),
        hashlib.sha256(serialized.encode()).hexdigest(),
        len(serialized.encode()),
        "elastic_periods",
        "ALNA test_integrate_elastic; ELASTIC_PERIOD_TAB=[1.0] years",
        (association_evidence,),
    )
    response = ResponseSource(model, source, association_evidence, True)

    return ModelSelection(response, response, REFERENCE_FRAME)
