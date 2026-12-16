"""Structured PDF parsing and OCR fallback preserving pages, tables, and figure IDs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import yaml

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

CANONICAL_SECTIONS = (
    "abstract",
    "introduction",
    "materials_and_methods",
    "experimental_conditions",
    "results",
    "references",
    "other",
)

_SECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abstract", re.compile(r"^(?:\d+(?:\.\d+)*\.?\s*)?abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"^(?:\d+(?:\.\d+)*\.?\s*)?introduction\b", re.IGNORECASE)),
    (
        "experimental_conditions",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:experimental\s+(?:setup|conditions|design|procedure)"
            r"|reactor\s+(?:configuration|design|setup)|operating\s+conditions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "materials_and_methods",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:materials?\s*(?:and|&)\s*methods?|methods?|"
            r"methodology|experimental\s+section)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "results",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:results?(?:\s*(?:and|&)\s*discussion)?|"
            r"discussion|conclusions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "references",
        re.compile(r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:references|bibliography)\b", re.IGNORECASE),
    ),
)

_TABLE_CAPTION_RE = re.compile(
    r"^(Table\s+\d+[A-Za-z]?)\b[:.\-\s]*(.*)$", re.IGNORECASE
)
_FIGURE_CAPTION_RE = re.compile(
    r"^((?:Fig\.?|Figure)\s+\d+[A-Za-z]?)\b[:.\-\s]*(.*)$", re.IGNORECASE
)
_HEADING_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,\-/()]{2,80}$")
_RELEVANT_REF_KEYWORDS = (
    "microbial fuel cell",
    "mfc",
    "power density",
    "coulombic",
    "polarization",
    "bioelectrochemical",
    "anode",
    "cathode",
    "wastewater",
    "doi",
)


@dataclass(frozen=True)
class ParsingConfig:
    """Configuration for PDF parsing and OCR fallback."""

    preferred_backend: str
    min_chars_per_page_for_text: int
    ocr_dpi: int
    parsed_cache_dir: Path


def load_parsing_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ParsingConfig:
    """Load document parsing configuration from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parsing = cfg["parsing"]
    return ParsingConfig(
        preferred_backend=str(parsing["preferred_backend"]),
        min_chars_per_page_for_text=int(parsing["min_chars_per_page_for_text"]),
        ocr_dpi=int(parsing["ocr_dpi"]),
        parsed_cache_dir=Path(parsing["parsed_cache_dir"]),
    )


def detect_needs_ocr(
    pdf_path: Path, min_chars_per_page: int = 50
) -> tuple[bool, list[dict[str, Any]]]:
    """Inspect PDF text layer per page to determine whether OCR is needed."""
    pages_meta: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            char_count = len(text)
            pages_meta.append(
                {
                    "page_number": idx,
                    "text": text,
                    "char_count": char_count,
                    "is_scanned_candidate": char_count < min_chars_per_page,
                }
            )
    if not pages_meta:
        return False, []
    avg_chars = sum(p["char_count"] for p in pages_meta) / len(pages_meta)
    needs_ocr = avg_chars < min_chars_per_page or all(
        p["is_scanned_candidate"] for p in pages_meta
    )
    return needs_ocr, pages_meta


def classify_section_heading(heading: str) -> str:
    """Map a raw section heading to a canonical MFC extraction section key."""
    cleaned = heading.strip().lstrip("#").strip()
    for section_key, pattern in _SECTION_RULES:
        if pattern.match(cleaned):
            return section_key
    return "other"


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _TABLE_CAPTION_RE.match(stripped) or _FIGURE_CAPTION_RE.match(stripped):
        return False
    if classify_section_heading(stripped) != "other":
        return True
    return bool(_HEADING_NUMBERED_RE.match(stripped))


def _filter_relevant_references(ref_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    relevant: list[dict[str, Any]] = []
    idx = 0
    for block in ref_blocks:
        page_num = block.get("page_number")
        for raw_line in str(block.get("text") or "").splitlines():
            line = raw_line.strip()
            if len(line) < 15:
                continue
            lower = line.lower()
            if any(kw in lower for kw in _RELEVANT_REF_KEYWORDS):
                idx += 1
                relevant.append(
                    {
                        "ref_id": f"ref_{idx}",
                        "page_number": page_num,
                        "text": line,
                    }
                )
    return relevant


def _empty_sections() -> dict[str, list[dict[str, Any]]]:
    return {key: [] for key in CANONICAL_SECTIONS}


def _extract_captions_from_pages(
    pages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    table_captions: list[dict[str, Any]] = []
    figure_captions: list[dict[str, Any]] = []
    for page in pages:
        page_no = page["page_number"]
        for line in str(page.get("text") or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            t_match = _TABLE_CAPTION_RE.match(stripped)
            if t_match:
                table_captions.append(
                    {
                        "table_id": t_match.group(1),
                        "page_number": page_no,
                        "caption": stripped,
                    }
                )
                continue
            f_match = _FIGURE_CAPTION_RE.match(stripped)
            if f_match:
                figure_captions.append(
                    {
                        "figure_id": f_match.group(1),
                        "page_number": page_no,
                        "caption": stripped,
                        "source_text": stripped,
                    }
                )
    return table_captions, figure_captions


def _run_rapidocr_on_page(page: pymupdf.Page, dpi: int, ocr_engine: Any) -> str:
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")
    output = ocr_engine(img_bytes)
    if output is None:
        return ""
    if hasattr(output, "txts"):
        txts = output.txts or ()
        return "\n".join(str(t) for t in txts if t).strip()
    if isinstance(output, tuple) and output:
        result = output[0] or ()
        return "\n".join(str(entry[1]) for entry in result if len(entry) >= 2 and entry[1]).strip()
    return ""


def _parse_with_pymupdf(
    pdf_path: Path,
    *,
    use_ocr: bool,
    ocr_dpi: int,
    pages_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    ocr_engine = None
    ocr_used = False
    if use_ocr:
        from rapidocr import RapidOCR

        ocr_engine = RapidOCR()

    pages: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    sections = _empty_sections()
    current_section = "other"
    current_heading = "Document Body"

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            meta = pages_meta[idx - 1] if idx - 1 < len(pages_meta) else {}
            text = str(meta.get("text") or "")
            if use_ocr and meta.get("is_scanned_candidate", True) and ocr_engine is not None:
                ocr_text = _run_rapidocr_on_page(page, ocr_dpi, ocr_engine)
                if ocr_text:
                    text = ocr_text
                    ocr_used = True

            pages.append(
                {
                    "page_number": idx,
                    "text": text,
                    "char_count": len(text),
                    "is_scanned_candidate": bool(meta.get("is_scanned_candidate", False)),
                }
            )

            # Extract tables using PyMuPDF table finder when available
            try:
                finder = page.find_tables()
                for t_idx, tbl in enumerate(getattr(finder, "tables", []), start=1):
                    extracted = tbl.extract() or []
                    if not extracted:
                        continue
                    headers = [str(c or "").strip() for c in extracted[0]]
                    rows = [[str(c or "").strip() for c in r] for r in extracted[1:]]
                    md_lines = [
                        "| " + " | ".join(headers) + " |",
                        "| " + " | ".join("---" for _ in headers) + " |",
                        *("| " + " | ".join(r) + " |" for r in rows),
                    ]
                    md = "\n".join(md_lines)
                    tables.append(
                        {
                            "table_id": f"Table_p{idx}_{t_idx}",
                            "page_number": idx,
                            "caption": None,
                            "headers": headers,
                            "rows": rows,
                            "markdown": md,
                            "source_text": md,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("PyMuPDF table detection skipped on page %s: %s", idx, exc)

            # Partition page text into canonical sections
            buffer: list[str] = []
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if _looks_like_heading(line):
                    if buffer:
                        sections[current_section].append(
                            {
                                "heading": current_heading,
                                "page_number": idx,
                                "text": "\n".join(buffer),
                            }
                        )
                        buffer = []
                    current_heading = line
                    current_section = classify_section_heading(line)
                else:
                    buffer.append(line)
            if buffer:
                sections[current_section].append(
                    {
                        "heading": current_heading,
                        "page_number": idx,
                        "text": "\n".join(buffer),
                    }
                )

    table_captions, figure_captions = _extract_captions_from_pages(pages)
    # Match detected Table N captions onto extracted tables on the same page
    for cap in table_captions:
        matched = next(
            (t for t in tables if t["page_number"] == cap["page_number"] and t["caption"] is None),
            None,
        )
        if matched is not None:
            matched["table_id"] = cap["table_id"]
            matched["caption"] = cap["caption"]
        else:
            tables.append(
                {
                    "table_id": cap["table_id"],
                    "page_number": cap["page_number"],
                    "caption": cap["caption"],
                    "headers": [],
                    "rows": [],
                    "markdown": cap["caption"],
                    "source_text": cap["caption"],
                }
            )

    relevant_references = _filter_relevant_references(sections["references"])
    full_markdown = "\n\n".join(
        f"## Page {p['page_number']}\n{p['text']}" for p in pages if p["text"]
    )
    return {
        "pdf_path": str(pdf_path),
        "parser_backend": "pymupdf_ocr" if ocr_used else "pymupdf",
        "ocr_used": ocr_used,
        "num_pages": len(pages),
        "pages": pages,
        "sections": sections,
        "tables": tables,
        "figure_captions": figure_captions,
        "relevant_references": relevant_references,
        "full_markdown": full_markdown,
    }


def _parse_with_docling(
    pdf_path: Path,
    *,
    use_ocr: bool,
    pages_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = use_ocr
    pipeline_options.do_table_structure = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    conv_result = converter.convert(pdf_path)
    doc = conv_result.document

    sections = _empty_sections()
    current_section = "other"
    current_heading = "Document Body"
    page_texts: dict[int, list[str]] = {p["page_number"]: [] for p in pages_meta}
    figure_captions: list[dict[str, Any]] = []

    for item in getattr(doc, "texts", []):
        text = str(getattr(item, "text", "") or "").strip()
        if not text:
            continue
        prov = getattr(item, "prov", None) or []
        page_no = int(prov[0].page_no) if prov and hasattr(prov[0], "page_no") else None
        if page_no is not None:
            page_texts.setdefault(page_no, []).append(text)

        label = str(getattr(item, "label", "")).lower()
        fig_match = _FIGURE_CAPTION_RE.match(text)
        if fig_match or "caption" in label:
            if fig_match:
                figure_captions.append(
                    {
                        "figure_id": fig_match.group(1),
                        "page_number": page_no,
                        "caption": text,
                        "source_text": text,
                    }
                )
                continue

        if "section_header" in label or "title" in label or _looks_like_heading(text):
            current_heading = text
            current_section = classify_section_heading(text)
            continue

        sections[current_section].append(
            {
                "heading": current_heading,
                "page_number": page_no,
                "text": text,
            }
        )

    tables: list[dict[str, Any]] = []
    for idx, table_item in enumerate(getattr(doc, "tables", []), start=1):
        prov = getattr(table_item, "prov", None) or []
        page_no = int(prov[0].page_no) if prov and hasattr(prov[0], "page_no") else None
        caption_text = None
        if hasattr(table_item, "caption_text"):
            try:
                caption_text = str(table_item.caption_text(doc) or "").strip() or None
            except Exception:  # noqa: BLE001
                caption_text = None

        headers: list[str] = []
        rows: list[list[str]] = []
        try:
            df = table_item.export_to_dataframe(doc=doc)
            headers = [str(col) for col in df.columns]
            rows = [[str(val) for val in row] for row in df.to_numpy().tolist()]
        except Exception:  # noqa: BLE001
            pass

        md = ""
        try:
            md = str(table_item.export_to_markdown(doc=doc))
        except Exception:  # noqa: BLE001
            md = ""

        table_id = f"Table_{idx}"
        if caption_text:
            m = _TABLE_CAPTION_RE.match(caption_text)
            if m:
                table_id = m.group(1)

        tables.append(
            {
                "table_id": table_id,
                "page_number": page_no,
                "caption": caption_text,
                "headers": headers,
                "rows": rows,
                "markdown": md,
                "source_text": md or (caption_text or ""),
            }
        )

    pages = [
        {
            "page_number": pno,
            "text": "\n".join(page_texts.get(pno, [])),
            "char_count": sum(len(s) for s in page_texts.get(pno, [])),
            "is_scanned_candidate": any(
                m["page_number"] == pno and m["is_scanned_candidate"] for m in pages_meta
            ),
        }
        for pno in sorted(page_texts)
    ]

    if not figure_captions:
        _, figure_captions = _extract_captions_from_pages(pages)

    relevant_references = _filter_relevant_references(sections["references"])
    full_markdown = doc.export_to_markdown() if hasattr(doc, "export_to_markdown") else ""

    return {
        "pdf_path": str(pdf_path),
        "parser_backend": "docling",
        "ocr_used": use_ocr,
        "num_pages": len(pages),
        "pages": pages,
        "sections": sections,
        "tables": tables,
        "figure_captions": figure_captions,
        "relevant_references": relevant_references,
        "full_markdown": full_markdown,
    }


def parse_document(
    pdf_path: Path,
    *,
    backend: str | None = None,
    force_ocr: bool | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Parse sections, tables, figure captions, and references from a PDF with OCR fallback."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    config = load_parsing_config(config_path)
    selected_backend = backend or config.preferred_backend
    needs_ocr, pages_meta = detect_needs_ocr(
        pdf_path, min_chars_per_page=config.min_chars_per_page_for_text
    )
    use_ocr = force_ocr if force_ocr is not None else needs_ocr

    if selected_backend == "docling":
        try:
            return _parse_with_docling(pdf_path, use_ocr=use_ocr, pages_meta=pages_meta)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Docling parsing failed for %s (%s); falling back to PyMuPDF/RapidOCR.",
                pdf_path,
                exc,
            )

    if selected_backend not in {"docling", "pymupdf"}:
        raise ValueError(f"Unsupported parsing backend: {selected_backend}")

    return _parse_with_pymupdf(
        pdf_path,
        use_ocr=use_ocr,
        ocr_dpi=config.ocr_dpi,
        pages_meta=pages_meta,
    )
