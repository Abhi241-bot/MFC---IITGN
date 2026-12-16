"""Phase 3 tests for document parsing, OCR fallback, table extraction, and figure prep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pymupdf
import pytest

from mfc.extraction.database import PaperRecord, list_digitized_figures, upsert_papers
from mfc.extraction.document_parser import detect_needs_ocr, parse_document
from mfc.extraction.figure_extractor import (
    classify_figure_caption,
    extract_figures,
    import_webplotdigitizer_csv,
)

matplotlib.use("Agg")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _create_sample_mfc_pdf(pdf_path: Path, chart_png: Path) -> None:
    """Create a synthetic multi-page PDF with MFC sections, a table, and a figure."""
    fig, ax = plt.subplots(figsize=(4, 3), dpi=150)
    ax.plot([0.0, 200.0, 400.0], [0.75, 0.45, 0.15])
    ax.set_xlabel("Current density (mA/m2)")
    ax.set_ylabel("Cell voltage (V)")
    fig.savefig(chart_png)
    plt.close(fig)

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "\n".join(
            [
                "Abstract",
                "An air-cathode microbial fuel cell fed with sodium acetate reached 420 mW/m2.",
                "1. Introduction",
                "Microbial fuel cells convert organic substrates directly into electricity.",
                "2. Materials and Methods",
                "Carbon brush anodes and Pt-coated carbon cloth cathodes were used.",
                "2.1 Experimental Conditions",
                "Temperature was maintained at 30 C and pH at 7.0 with 1000 ohm load.",
            ]
        ),
        fontsize=11,
    )

    p2 = doc.new_page()
    p2.insert_text(
        (50, 50),
        "\n".join(
            [
                "3. Results and Discussion",
                "Table 1 Summary of reactor performance across substrates",
            ]
        ),
        fontsize=11,
    )
    # Draw bordered table grid so PyMuPDF find_tables() detects rows/columns
    x0, y0, col_w, row_h = 50, 85, 130, 24
    table_data = [
        ["Substrate", "OCV (V)", "Pmax (mW/m2)"],
        ["Acetate", "0.74", "420"],
        ["Glucose", "0.68", "310"],
    ]
    for r_idx, row in enumerate(table_data):
        for c_idx, cell in enumerate(row):
            rect = pymupdf.Rect(
                x0 + c_idx * col_w,
                y0 + r_idx * row_h,
                x0 + (c_idx + 1) * col_w,
                y0 + (r_idx + 1) * row_h,
            )
            p2.draw_rect(rect, color=(0, 0, 0), width=1)
            p2.insert_text((rect.x0 + 6, rect.y0 + 16), cell, fontsize=10)

    p2.insert_image(pymupdf.Rect(50, 180, 350, 400), filename=str(chart_png))
    p2.insert_text(
        (50, 420),
        "\n".join(
            [
                "Fig. 1 Polarization and power density curves for acetate-fed MFC.",
                "Fig. 2 SEM micrograph of the pristine carbon felt surface.",
                "References",
                "[1] Logan BE et al., Microbial fuel cell methodology and power density, 2006.",
                "[2] General textbook on physical chemistry, 1999.",
            ]
        ),
        fontsize=10,
    )
    doc.save(pdf_path)
    doc.close()


def _create_scanned_image_pdf(pdf_path: Path, tmp_dir: Path) -> None:
    """Render text onto an image and embed it into a PDF with no text layer."""
    tmp_src = tmp_dir / "text_src.pdf"
    d1 = pymupdf.open()
    page = d1.new_page()
    page.insert_text(
        (40, 80),
        "Abstract\nMicrobial fuel cell scanned page OCV 0.72 V and Pmax 350 mW/m2.",
        fontsize=16,
    )
    d1.save(tmp_src)
    d1.close()

    d_render = pymupdf.open(tmp_src)
    pix = d_render[0].get_pixmap(dpi=200)
    scan_png = tmp_dir / "scan_page.png"
    pix.save(scan_png)
    d_render.close()

    d_scan = pymupdf.open()
    p_scan = d_scan.new_page(width=pix.width, height=pix.height)
    p_scan.insert_image(p_scan.rect, filename=str(scan_png))
    d_scan.save(pdf_path)
    d_scan.close()


def test_parse_document_sections_tables_captions_and_refs(tmp_path: Path) -> None:
    """Extracts structured sections, table IDs, figure captions, and relevant references."""
    pdf_path = tmp_path / "sample_mfc.pdf"
    chart_png = tmp_path / "chart.png"
    _create_sample_mfc_pdf(pdf_path, chart_png)

    needs_ocr, _ = detect_needs_ocr(pdf_path)
    assert needs_ocr is False

    parsed = parse_document(pdf_path, backend="pymupdf")
    assert parsed["num_pages"] == 2
    assert parsed["ocr_used"] is False
    assert parsed["sections"]["abstract"]
    assert parsed["sections"]["introduction"]
    assert parsed["sections"]["materials_and_methods"]
    assert parsed["sections"]["experimental_conditions"]
    assert parsed["sections"]["results"]
    assert parsed["sections"]["abstract"][0]["page_number"] == 1
    assert "420 mW/m2" in parsed["sections"]["abstract"][0]["text"]

    assert parsed["tables"], "Expected at least one extracted table"
    table = parsed["tables"][0]
    assert table["table_id"] == "Table 1"
    assert table["page_number"] == 2
    assert "Acetate" in table["source_text"]

    fig_ids = [c["figure_id"] for c in parsed["figure_captions"]]
    assert "Fig. 1" in fig_ids
    assert "Fig. 2" in fig_ids
    assert len(parsed["relevant_references"]) == 1
    assert "Microbial fuel cell" in parsed["relevant_references"][0]["text"]


def test_parse_scanned_pdf_triggers_ocr(tmp_path: Path) -> None:
    """Image-only PDF triggers RapidOCR and recovers readable text."""
    scan_pdf = tmp_path / "scanned_mfc.pdf"
    _create_scanned_image_pdf(scan_pdf, tmp_path)

    needs_ocr, _ = detect_needs_ocr(scan_pdf)
    assert needs_ocr is True

    parsed = parse_document(scan_pdf, backend="pymupdf")
    assert parsed["ocr_used"] is True
    assert parsed["parser_backend"] == "pymupdf_ocr"
    combined_text = " ".join(p["text"] for p in parsed["pages"]).lower()
    assert "microbial" in combined_text or "ocv" in combined_text


def test_figure_classification_extraction_and_wpd_import(tmp_path: Path) -> None:
    """Identifies electrochemical curves, stores manifests outside Git, and imports WPD CSV."""
    pdf_path = tmp_path / "sample_mfc.pdf"
    chart_png = tmp_path / "chart.png"
    _create_sample_mfc_pdf(pdf_path, chart_png)

    pol_cls = classify_figure_caption(
        "Fig. 1 Polarization and power density curves for acetate-fed MFC."
    )
    sem_cls = classify_figure_caption("Fig. 2 SEM micrograph of the pristine carbon felt surface.")
    assert pol_cls["is_relevant"] is True
    assert "polarization_curve" in pol_cls["figure_types"]
    assert "power_density_curve" in pol_cls["figure_types"]
    assert sem_cls["is_relevant"] is False

    # Rejects inside-Git figure output dir
    with pytest.raises(ValueError, match="outside Git"):
        extract_figures(pdf_path, REPO_ROOT / "data" / "figures")

    fig_out = tmp_path / "figures_out"
    prepared = extract_figures(
        pdf_path, fig_out, paper_id="doi:10.1000/sample.1", only_relevant=True
    )
    assert len(prepared) == 1
    item = prepared[0]
    assert item["figure_id"] == "Fig. 1"
    assert item["verification_status"] == "pending"
    assert Path(item["original_figure_path"]).exists()
    assert Path(item["manifest_path"]).exists()
    manifest_json = json.loads(Path(item["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_json["digitized_points"] == []

    # Import WebPlotDigitizer CSV and verify separate SQLite storage
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(
        db_path,
        [PaperRecord(title="Sample MFC Paper", doi="10.1000/sample.1", source_apis=("openalex",))],
    )
    wpd_csv = tmp_path / "wpd_points.csv"
    wpd_csv.write_text("x,y\n0.0,0.75\n200.0,0.45\n400.0,0.15\n", encoding="utf-8")

    rec_id = import_webplotdigitizer_csv(
        wpd_csv,
        db_path=db_path,
        paper_id="doi:10.1000/sample.1",
        figure_id=item["figure_id"],
        original_figure_path=item["original_figure_path"],
        x_axis_unit="mA/m2",
        y_axis_unit="V",
        axis_calibration={"x_min": 0.0, "x_max": 400.0, "y_min": 0.0, "y_max": 0.8},
        page_number=item["page_number"],
        caption=item["caption"],
        figure_types=item["figure_types"],
    )
    assert rec_id
    stored_figs = list_digitized_figures(db_path, paper_id="doi:10.1000/sample.1")
    assert len(stored_figs) == 1
    assert stored_figs[0]["x_axis_unit"] == "mA/m2"
    assert stored_figs[0]["y_axis_unit"] == "V"
    assert len(stored_figs[0]["digitized_points"]) == 3
    assert stored_figs[0]["verification_status"] == "pending"
