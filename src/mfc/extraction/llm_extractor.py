"""Configurable LLM-based structured MFC extraction with full source provenance."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from tenacity import retry, stop_after_attempt, wait_exponential

from mfc.extraction.data_validator import parse_numeric_string
from mfc.extraction.database import save_extracted_experiments

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

MFC_EXTRACTION_FIELDS: tuple[str, ...] = (
    "reactor_configuration",
    "substrate",
    "substrate_concentration",
    "cod",
    "anode_material",
    "cathode_material",
    "anode_area",
    "cathode_area",
    "reactor_volume",
    "temperature",
    "ph",
    "conductivity",
    "external_resistance",
    "ocv",
    "internal_resistance",
    "maximum_power_density",
    "coulombic_efficiency",
    "cod_removal",
)

_MISSING_STRINGS = frozenset({"", "none", "null", "na", "n/a", "not reported", "unknown", "-"})


@dataclass(frozen=True)
class ExtractionConfig:
    """Configuration for LLM extraction and verification safeguards."""

    llm_provider: str
    llm_model: str | None
    temperature: float
    max_tokens: int
    max_retries: int
    request_timeout_s: float
    low_confidence_threshold: float
    require_human_approval: bool


def load_extraction_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ExtractionConfig:
    """Load LLM extraction settings from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ext = cfg["extraction"]
    return ExtractionConfig(
        llm_provider=str(ext["llm_provider"]),
        llm_model=ext.get("llm_model"),
        temperature=float(ext["temperature"]),
        max_tokens=int(ext.get("max_tokens", 4096)),
        max_retries=int(ext.get("max_retries", 3)),
        request_timeout_s=float(ext.get("request_timeout_s", 60.0)),
        low_confidence_threshold=float(ext.get("low_confidence_threshold", 0.7)),
        require_human_approval=bool(ext.get("require_human_approval", True)),
    )


class LLMProvider(Protocol):
    """Protocol for configurable LLM completion providers."""

    model_name: str

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return a JSON string completing the structured extraction prompt."""


class CallableLLMProvider:
    """Adapter wrapping any `(system_prompt, user_prompt) -> str` callable."""

    def __init__(self, fn: Callable[[str, str], str], model_name: str = "custom") -> None:
        self._fn = fn
        self.model_name = model_name

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Invoke the wrapped callable."""
        return self._fn(system_prompt, user_prompt)


class LiteLLMProvider:
    """Configurable multi-provider LLM client backed by LiteLLM."""

    def __init__(self, config: ExtractionConfig) -> None:
        try:
            from dotenv import load_dotenv

            env_path = Path(".env")
            if env_path.exists():
                load_dotenv(dotenv_path=env_path)
        except ImportError:
            pass
        if not os.getenv("GEMINI_API_KEY") and os.getenv("GOOGLE_API_KEY"):
            os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
        if not config.llm_model:
            raise ValueError(
                "extraction.llm_model is not configured in configs/default.yaml "
                "(or pass an explicit provider/model)."
            )
        self.model_name = config.llm_model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens
        self._max_retries = config.max_retries
        self._timeout = config.request_timeout_s

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Call LiteLLM completion with retry logic and JSON response formatting."""
        import litellm

        litellm.drop_params = True

        @retry(
            stop=stop_after_attempt(max(1, self._max_retries)),
            wait=wait_exponential(multiplier=1, min=1, max=16),
            reraise=True,
        )
        def _call() -> str:
            try:
                response = litellm.completion(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    timeout=self._timeout,
                    response_format=PaperExtractionResponse,
                )
            except Exception as exc:
                if "response_format" not in str(exc).lower() and "schema" not in str(exc).lower():
                    raise
                response = litellm.completion(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    timeout=self._timeout,
                    response_format={"type": "json_object"},
                )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty response returned by LLM provider")
            return str(content)

        return _call()


class ExtractedField(BaseModel):
    """Single extracted parameter measurement with provenance and non-approval status."""

    raw_value: str | float | int | None = None
    raw_numeric: float | None = None
    raw_unit: str | None = None
    harmonized_value: float | None = None
    harmonized_unit: str | None = None
    harmonization_justification: str | None = None
    reported: bool = False
    extraction_method: Literal["reported", "calculated", "figure_digitized"] = "reported"
    page_number: int | None = None
    source_location: str | None = None
    table_or_figure_id: str | None = None
    source_text: str | None = None
    extraction_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    verification_status: Literal["pending", "needs_review"] = "pending"
    is_flagged: bool = False
    flag_reason: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_or_scalar(cls, value: Any) -> Any:
        if value is None:
            return {}
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return {"raw_value": value, "reported": True}
        return value

    @field_validator("verification_status", mode="before")
    @classmethod
    def _block_auto_approval(cls, value: Any) -> str:
        if value == "needs_review":
            return "needs_review"
        return "pending"


class ExtractedExperiment(BaseModel):
    """One experimental MFC condition extracted from a single paper."""

    experiment_label: str | None = None
    pmax_basis: Literal["anode_area", "cathode_area", "reactor_volume"] | None = None
    pmax_measurement_method: str | None = None
    is_review_paper_warning: bool = False
    ambiguities: list[str] = Field(default_factory=list)
    notes: str | None = None

    reactor_configuration: ExtractedField = Field(default_factory=ExtractedField)
    substrate: ExtractedField = Field(default_factory=ExtractedField)
    substrate_concentration: ExtractedField = Field(default_factory=ExtractedField)
    cod: ExtractedField = Field(default_factory=ExtractedField)
    anode_material: ExtractedField = Field(default_factory=ExtractedField)
    cathode_material: ExtractedField = Field(default_factory=ExtractedField)
    anode_area: ExtractedField = Field(default_factory=ExtractedField)
    cathode_area: ExtractedField = Field(default_factory=ExtractedField)
    reactor_volume: ExtractedField = Field(default_factory=ExtractedField)
    temperature: ExtractedField = Field(default_factory=ExtractedField)
    ph: ExtractedField = Field(default_factory=ExtractedField)
    conductivity: ExtractedField = Field(default_factory=ExtractedField)
    external_resistance: ExtractedField = Field(default_factory=ExtractedField)
    ocv: ExtractedField = Field(default_factory=ExtractedField)
    internal_resistance: ExtractedField = Field(default_factory=ExtractedField)
    maximum_power_density: ExtractedField = Field(default_factory=ExtractedField)
    coulombic_efficiency: ExtractedField = Field(default_factory=ExtractedField)
    cod_removal: ExtractedField = Field(default_factory=ExtractedField)


class PaperExtractionResponse(BaseModel):
    """Top-level structured LLM output for a parsed paper."""

    is_primary_experimental_study: bool | None = None
    paper_notes: str | None = None
    experiments: list[ExtractedExperiment] = Field(default_factory=list)


def _is_missing_raw(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip().lower() in _MISSING_STRINGS:
        return True
    return False


def _coerce_numeric(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        return parse_numeric_string(val)
    return None


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def build_extraction_prompt(
    parsed_document: dict[str, Any],
    *,
    paper_id: str,
    doi: str | None = None,
) -> tuple[str, str]:
    """Construct strict zero-fabrication system and user prompts from parsed document sections."""
    system_prompt = (
        "You are a scientific data extraction engine for microbial fuel cell (MFC) experiments.\n"
        "Strict rules:\n"
        "1. NEVER invent, estimate, or fill in missing values. If unreported, set raw_value=null, "
        "raw_unit=null, harmonized_value=null, reported=false.\n"
        "2. Create one separate object in `experiments` for each distinct reactor/condition.\n"
        "3. Never treat review papers as primary experimental data; if the paper is a review or "
        "simulation-only paper, set is_primary_experimental_study=false and "
        "is_review_paper_warning=true.\n"
        "4. For every reported field, include page_number, source_location, table_or_figure_id "
        "(when applicable), and exact supporting source_text quote.\n"
        "5. Set extraction_method to 'reported', 'calculated', or 'figure_digitized'.\n"
        "6. Only populate harmonized_value and harmonized_unit if unit conversion is strictly "
        "justified from reported values and provide harmonization_justification; otherwise null.\n"
        "7. Never mix power-density bases: specify pmax_basis as 'anode_area', 'cathode_area', "
        "'reactor_volume', or null if ambiguous.\n"
        "8. Set verification_status to 'pending' or 'needs_review' (NEVER 'approved').\n"
        "9. Output valid JSON matching: {\"is_primary_experimental_study\": bool|null, "
        "\"paper_notes\": str|null, \"experiments\": [{\"experiment_label\": str|null, "
        "\"pmax_basis\": \"anode_area\"|\"cathode_area\"|\"reactor_volume\"|null, "
        "\"pmax_measurement_method\": str|null, \"is_review_paper_warning\": bool, "
        "\"ambiguities\": [str], \"notes\": str|null, <parameter_name>: {\"raw_value\": "
        "str|number|null, \"raw_numeric\": number|null, \"raw_unit\": str|null, "
        "\"harmonized_value\": number|null, \"harmonized_unit\": str|null, "
        "\"harmonization_justification\": str|null, \"reported\": bool, "
        "\"extraction_method\": \"reported\"|\"calculated\"|\"figure_digitized\", "
        "\"page_number\": int|null, \"source_location\": str|null, "
        "\"table_or_figure_id\": str|null, \"source_text\": str|null, "
        "\"extraction_confidence\": number|null, "
        "\"verification_status\": \"pending\"|\"needs_review\"}}]} "
        "for every parameter key: "
        + ", ".join(MFC_EXTRACTION_FIELDS)
        + "."
    )

    sections = parsed_document.get("sections") or {}
    chunks: list[str] = [f"paper_id: {paper_id}", f"doi: {doi or 'null'}"]
    for sec_name in (
        "abstract",
        "materials_and_methods",
        "experimental_conditions",
        "results",
        "other",
    ):
        blocks = sections.get(sec_name) or []
        if not blocks:
            continue
        chunks.append(f"=== SECTION: {sec_name} ===")
        for blk in blocks:
            page_no = blk.get("page_number")
            heading = blk.get("heading") or sec_name
            text = str(blk.get("text") or "").strip()
            if text:
                chunks.append(f"[Page {page_no} | {heading}]\n{text}")

    tables = parsed_document.get("tables") or []
    if tables:
        chunks.append("=== TABLES ===")
        for tbl in tables:
            chunks.append(
                f"[Page {tbl.get('page_number')} | {tbl.get('table_id')}]\n"
                f"Caption: {tbl.get('caption')}\n{tbl.get('markdown') or tbl.get('source_text')}"
            )

    captions = parsed_document.get("figure_captions") or []
    if captions:
        chunks.append("=== FIGURE CAPTIONS ===")
        for cap in captions:
            chunks.append(
                f"[Page {cap.get('page_number')} | {cap.get('figure_id')}] {cap.get('caption')}"
            )

    user_prompt = "\n\n".join(chunks)
    return system_prompt, user_prompt


def enforce_extraction_integrity(
    parsed_response: PaperExtractionResponse,
    *,
    paper_id: str,
    doi: str | None,
    low_confidence_threshold: float,
) -> list[dict[str, Any]]:
    """Normalize extracted fields, enforce null missingness, and flag ambiguities."""
    normalized_records: list[dict[str, Any]] = []
    # A paper the LLM itself reports as non-primary (review/simulation-only) must never pass
    # silently as an ordinary pending experiment: flag every experiment for human review.
    paper_not_primary = parsed_response.is_primary_experimental_study is False

    for idx, exp in enumerate(parsed_response.experiments, start=1):
        ambiguities = list(exp.ambiguities)
        if paper_not_primary:
            ambiguities.append(
                "LLM reported is_primary_experimental_study=false (possible review or "
                "simulation-only paper); verify before use"
            )
        exp_needs_review = bool(exp.is_review_paper_warning or ambiguities)
        measurements_out: dict[str, dict[str, Any]] = {}

        for field_name in MFC_EXTRACTION_FIELDS:
            fld: ExtractedField = getattr(exp, field_name)
            flags: list[str] = []

            if _is_missing_raw(fld.raw_value):
                measurements_out[field_name] = {
                    "raw_value": None,
                    "raw_numeric": None,
                    "raw_unit": None,
                    "harmonized_value": None,
                    "harmonized_unit": None,
                    "harmonization_justification": None,
                    "reported": False,
                    "extraction_method": fld.extraction_method,
                    "page_number": None,
                    "source_location": None,
                    "table_or_figure_id": None,
                    "source_text": None,
                    "extraction_confidence": fld.extraction_confidence,
                    "verification_status": "pending",
                    "is_flagged": False,
                    "flag_reason": None,
                }
                continue

            raw_numeric = fld.raw_numeric if fld.raw_numeric is not None else _coerce_numeric(
                fld.raw_value
            )
            harmonized_val = fld.harmonized_value
            harmonized_unit = fld.harmonized_unit
            justification = (fld.harmonization_justification or "").strip() or None
            if harmonized_val is not None and justification is None:
                harmonized_val = None
                harmonized_unit = None
                flags.append("Dropped harmonized_value lacking conversion justification")

            source_text = (fld.source_text or "").strip() or None
            if source_text is None:
                flags.append("Missing supporting source_text quote")

            if (
                fld.extraction_confidence is not None
                and fld.extraction_confidence < low_confidence_threshold
            ):
                flags.append(
                    f"Low extraction confidence ({fld.extraction_confidence:.2f} < "
                    f"{low_confidence_threshold:.2f})"
                )

            if fld.extraction_method in {"calculated", "figure_digitized"}:
                flags.append(f"Non-direct value ({fld.extraction_method}) requires verification")

            if field_name == "maximum_power_density" and exp.pmax_basis is None:
                flags.append(
                    "Missing pmax_basis (anode_area vs cathode_area vs reactor_volume)"
                )

            is_flagged = bool(flags)
            status = (
                "needs_review"
                if is_flagged or fld.verification_status == "needs_review"
                else "pending"
            )
            if status == "needs_review":
                exp_needs_review = True

            measurements_out[field_name] = {
                "raw_value": fld.raw_value,
                "raw_numeric": raw_numeric,
                "raw_unit": fld.raw_unit,
                "harmonized_value": harmonized_val,
                "harmonized_unit": harmonized_unit,
                "harmonization_justification": justification,
                "reported": True,
                "extraction_method": fld.extraction_method,
                "page_number": fld.page_number,
                "source_location": fld.source_location,
                "table_or_figure_id": fld.table_or_figure_id,
                "source_text": source_text,
                "extraction_confidence": fld.extraction_confidence,
                "verification_status": status,
                "is_flagged": is_flagged,
                "flag_reason": "; ".join(flags) if flags else None,
            }

        notes_parts = []
        if exp.notes:
            notes_parts.append(exp.notes)
        if ambiguities:
            notes_parts.append("Ambiguities: " + "; ".join(ambiguities))

        normalized_records.append(
            {
                "experiment_id": f"{paper_id}::exp_{idx}",
                "paper_id": paper_id,
                "doi": doi,
                "experiment_label": exp.experiment_label or f"Experiment {idx}",
                "reactor_configuration": measurements_out["reactor_configuration"]["raw_value"],
                "substrate": measurements_out["substrate"]["raw_value"],
                "anode_material": measurements_out["anode_material"]["raw_value"],
                "cathode_material": measurements_out["cathode_material"]["raw_value"],
                "pmax_basis": exp.pmax_basis,
                "pmax_measurement_method": exp.pmax_measurement_method,
                "is_primary_experimental_study": parsed_response.is_primary_experimental_study,
                "is_review_paper_warning": exp.is_review_paper_warning,
                "ambiguities": ambiguities,
                "notes": " | ".join(notes_parts) if notes_parts else None,
                "verification_status": "needs_review" if exp_needs_review else "pending",
                "measurements": measurements_out,
            }
        )

    return normalized_records


def extract_experiments(
    parsed_document: dict[str, Any],
    *,
    paper_id: str | None = None,
    doi: str | None = None,
    provider: LLMProvider | Callable[[str, str], str] | None = None,
    db_path: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> list[dict[str, Any]]:
    """Extract structured MFC observations with full provenance and zero invented values."""
    config = load_extraction_config(config_path)
    resolved_paper_id = paper_id or Path(str(parsed_document.get("pdf_path") or "paper")).stem

    active_provider: LLMProvider
    if provider is None:
        active_provider = LiteLLMProvider(config)
    elif callable(provider):
        active_provider = CallableLLMProvider(provider, model_name="callable")
    else:
        active_provider = provider

    system_prompt, user_prompt = build_extraction_prompt(
        parsed_document,
        paper_id=resolved_paper_id,
        doi=doi,
    )
    raw_json_text = _strip_code_fences(active_provider.complete(system_prompt, user_prompt))
    payload = json.loads(raw_json_text)
    if isinstance(payload, list):
        if len(payload) == 1 and isinstance(payload[0], dict) and "experiments" in payload[0]:
            payload = payload[0]
        else:
            payload = {"experiments": payload}
    parsed_response = PaperExtractionResponse.model_validate(payload)

    records = enforce_extraction_integrity(
        parsed_response,
        paper_id=resolved_paper_id,
        doi=doi,
        low_confidence_threshold=config.low_confidence_threshold,
    )

    if db_path is not None and records:
        save_extracted_experiments(
            db_path,
            paper_id=resolved_paper_id,
            doi=doi,
            experiments=records,
            extractor=f"llm:{active_provider.model_name}",
        )

    return records
