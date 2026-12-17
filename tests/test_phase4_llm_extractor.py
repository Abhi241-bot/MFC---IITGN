"""Phase 4 unit tests for configurable LLM extraction, provenance, and safety guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mfc.extraction.database import (
    PaperRecord,
    export_verified_observations,
    list_experiments,
    upsert_papers,
)
from mfc.extraction.llm_extractor import (
    LiteLLMProvider,
    build_extraction_prompt,
    extract_experiments,
    load_extraction_config,
)


def _sample_parsed_doc() -> dict[str, object]:
    return {
        "pdf_path": "external/sample.pdf",
        "sections": {
            "abstract": [
                {
                    "heading": "Abstract",
                    "page_number": 1,
                    "text": "Dual-chamber MFC fed with acetate produced 450 mW/m2.",
                }
            ],
            "materials_and_methods": [
                {
                    "heading": "2. Materials and Methods",
                    "page_number": 2,
                    "text": "Carbon brush anode (25 cm2) and Pt cloth cathode (25 cm2), 250 mL.",
                }
            ],
            "experimental_conditions": [
                {
                    "heading": "2.1 Operating Conditions",
                    "page_number": 2,
                    "text": "Temperature 30 C, pH 7.0, external resistance 1000 ohm.",
                }
            ],
            "results": [],
        },
        "tables": [
            {
                "table_id": "Table 1",
                "page_number": 3,
                "caption": "Table 1 MFC performance",
                "markdown": (
                    "| Substrate | Pmax (mW/m2) | CE (%) |\n"
                    "|---|---|---|\n| Acetate | 450 | 32 |"
                ),
                "source_text": "Acetate | 450 | 32",
            }
        ],
        "figure_captions": [
            {
                "figure_id": "Fig. 1",
                "page_number": 4,
                "caption": "Fig. 1 Polarization curve showing OCV 0.72 V.",
            }
        ],
    }


def test_litellm_provider_requires_configured_model() -> None:
    """LiteLLMProvider fails clearly when llm_model is null in config."""
    cfg = replace(load_extraction_config(), llm_model=None)
    assert cfg.require_human_approval is True
    with pytest.raises(ValueError, match="llm_model"):
        LiteLLMProvider(cfg)


def test_prompt_contains_provenance_and_anti_fabrication_rules() -> None:
    """Prompt includes paper identifiers, page numbers, table IDs, and strict null rules."""
    sys_p, user_p = build_extraction_prompt(
        _sample_parsed_doc(), paper_id="doi:10.1000/mfc.1", doi="10.1000/mfc.1"
    )
    assert "NEVER invent" in sys_p
    assert "NEVER 'approved'" in sys_p
    assert "doi:10.1000/mfc.1" in user_p
    assert "[Page 3 | Table 1]" in user_p
    assert "[Page 4 | Fig. 1]" in user_p


def test_extract_experiments_enforces_nulls_flags_and_no_auto_approval(tmp_path: Path) -> None:
    """Extracts experiments, enforces nulls/flags, and blocks auto-approval."""
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(
        db_path,
        [
            PaperRecord(
                title="Acetate vs Glucose MFC",
                doi="10.1000/mfc.1",
                source_apis=("openalex",),
            )
        ],
    )

    mock_payload = {
        "is_primary_experimental_study": True,
        "paper_notes": "Two reactors compared.",
        "experiments": [
            {
                "experiment_label": "Reactor A (Acetate)",
                "pmax_basis": "anode_area",
                "pmax_measurement_method": "polarization_curve",
                "reactor_configuration": {
                    "raw_value": "dual-chamber",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 1,
                    "source_location": "Abstract",
                    "source_text": "Dual-chamber MFC fed with acetate",
                    "extraction_confidence": 0.95,
                    "verification_status": "approved",  # LLM tries to self-approve!
                },
                "substrate": {
                    "raw_value": "sodium acetate",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 1,
                    "source_location": "Abstract",
                    "source_text": "fed with acetate",
                    "extraction_confidence": 0.95,
                },
                "anode_area": {
                    "raw_value": "25",
                    "raw_unit": "cm2",
                    "harmonized_value": 0.0025,
                    "harmonized_unit": "m2",
                    "harmonization_justification": "25 cm2 * 1e-4 m2/cm2 = 0.0025 m2",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 2,
                    "source_location": "Materials and Methods",
                    "source_text": "Carbon brush anode (25 cm2)",
                    "extraction_confidence": 0.9,
                },
                "conductivity": {
                    "raw_value": "N/A",
                    "reported": True,
                    "extraction_confidence": 0.8,
                },
                "ocv": {
                    "raw_value": "0.72",
                    "raw_unit": "V",
                    "reported": True,
                    "extraction_method": "figure_digitized",
                    "page_number": 4,
                    "source_location": "Figure 1",
                    "table_or_figure_id": "Fig. 1",
                    "source_text": "Polarization curve showing OCV 0.72 V.",
                    "extraction_confidence": 0.85,
                },
                "maximum_power_density": {
                    "raw_value": "450",
                    "raw_unit": "mW/m2",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 3,
                    "source_location": "Table 1",
                    "table_or_figure_id": "Table 1",
                    "source_text": "Acetate | 450 | 32",
                    "extraction_confidence": 0.96,
                },
            },
            {
                "experiment_label": "Reactor B (Ambiguous)",
                "pmax_basis": None,
                "maximum_power_density": {
                    "raw_value": "310",
                    "raw_unit": "mW/m2",
                    "harmonized_value": 310.0,
                    "harmonized_unit": "mW/m2",
                    # Missing harmonization_justification and missing source_text!
                    "reported": True,
                    "extraction_method": "calculated",
                    "extraction_confidence": 0.5,
                },
            },
        ],
    }

    def fake_llm(system_prompt: str, user_prompt: str) -> str:
        return "```json\n" + json.dumps(mock_payload) + "\n```"

    extracted = extract_experiments(
        _sample_parsed_doc(),
        paper_id="doi:10.1000/mfc.1",
        doi="10.1000/mfc.1",
        provider=fake_llm,
        db_path=db_path,
    )

    assert len(extracted) == 2
    exp1, exp2 = extracted
    # Auto-approval strictly blocked
    assert exp1["verification_status"] != "approved"
    assert exp1["measurements"]["reactor_configuration"]["verification_status"] == "pending"
    # "N/A" normalized to null + reported=False
    assert exp1["measurements"]["conductivity"]["raw_value"] is None
    assert exp1["measurements"]["conductivity"]["reported"] is False
    # Valid justified harmonization preserved
    assert exp1["measurements"]["anode_area"]["harmonized_value"] == 0.0025
    # Figure-digitized value flagged for human review
    assert exp1["measurements"]["ocv"]["is_flagged"] is True
    assert exp1["measurements"]["ocv"]["verification_status"] == "needs_review"

    # Exp 2: unjustified harmonization dropped; missing basis/source & low conf flagged
    pmax2 = exp2["measurements"]["maximum_power_density"]
    assert pmax2["harmonized_value"] is None
    assert pmax2["is_flagged"] is True
    assert pmax2["verification_status"] == "needs_review"
    assert "Missing pmax_basis" in (pmax2["flag_reason"] or "")
    assert "Missing supporting source_text" in (pmax2["flag_reason"] or "")
    assert "Low extraction confidence" in (pmax2["flag_reason"] or "")

    # Verify DB storage & that verified-only export still returns 0 rows before human approval
    stored = list_experiments(db_path, paper_id="doi:10.1000/mfc.1")
    assert len(stored) == 2
    assert len(stored[0]["measurements"]) == 18
    assert all(m["verification_status"] != "approved" for e in stored for m in e["measurements"])
    assert export_verified_observations(db_path).empty


def test_extract_experiments_accepts_top_level_json_list() -> None:
    """Normalizes top-level JSON list responses from providers into PaperExtractionResponse."""
    list_payload = [
        {
            "experiment_label": "MFC-List",
            "pmax_basis": "anode_area",
            "maximum_power_density": {
                "raw_value": "512",
                "raw_unit": "mW/m2",
                "reported": True,
                "extraction_method": "reported",
                "page_number": 3,
                "source_location": "Table 1",
                "source_text": "MFC-List achieved 512 mW/m2",
                "extraction_confidence": 0.9,
            },
        }
    ]
    wrapped_payload = [{"is_primary_experimental_study": True, "experiments": list_payload}]

    for candidate in (list_payload, wrapped_payload):
        records = extract_experiments(
            _sample_parsed_doc(),
            paper_id="doi:10.1000/mfc.list",
            doi="10.1000/mfc.list",
            provider=lambda _s, _u, data=candidate: json.dumps(data),
        )
        assert len(records) == 1
        assert records[0]["experiment_label"] == "MFC-List"
        assert records[0]["measurements"]["maximum_power_density"]["raw_value"] == "512"
