"""Polarization/power-density figure detection and digitization metadata tracking."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from mfc.extraction.database import save_digitized_figure
from mfc.extraction.document_parser import parse_document
from mfc.extraction.pdf_downloader import ensure_outside_git

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass(frozen=True)
class FigureConfig:
    """Configuration for electrochemical curve figure detection and extraction."""

    output_dir: Path
    render_dpi: int
    polarization_keywords: tuple[str, ...]
    power_density_keywords: tuple[str, ...]
    voltage_current_keywords: tuple[str, ...]


def load_figure_config(config_path: Path = DEFAULT_CONFIG_PATH) -> FigureConfig:
    """Load figure extraction keywords and output settings from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fig = cfg["figures"]
    return FigureConfig(
        output_dir=Path(fig["output_dir"]),
        render_dpi=int(fig["render_dpi"]),
        polarization_keywords=tuple(str(k).lower() for k in fig["polarization_keywords"]),
        power_density_keywords=tuple(str(k).lower() for k in fig["power_density_keywords"]),
        voltage_current_keywords=tuple(str(k).lower() for k in fig["voltage_current_keywords"]),
    )


def classify_figure_caption(
    caption: str,
    config: FigureConfig | None = None,
) -> dict[str, Any]:
    """Identify whether a figure caption describes polarization, power-density, or V-I curves."""
    active_cfg = config or load_figure_config()
    lower = caption.lower()

    types: list[str] = []
    matched: list[str] = []

    pol_hits = [kw for kw in active_cfg.polarization_keywords if kw in lower]
    if pol_hits:
        types.append("polarization_curve")
        matched.extend(pol_hits)

    pd_hits = [kw for kw in active_cfg.power_density_keywords if kw in lower]
    if pd_hits:
        types.append("power_density_curve")
        matched.extend(pd_hits)

    vi_hits = [kw for kw in active_cfg.voltage_current_keywords if kw in lower]
    if vi_hits:
        types.append("voltage_current")
        matched.extend(vi_hits)

    return {
        "is_relevant": bool(types),
        "figure_types": types,
        "matched_keywords": sorted(set(matched)),
    }


def _sanitize_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "figure"


def _empty_axis_calibration() -> dict[str, Any]:
    return {
        "x_axis": {
            "label": None,
            "unit": None,
            "pixel_p1": None,
            "pixel_p2": None,
            "value_1": None,
            "value_2": None,
            "scale": "linear",
        },
        "y_axis": {
            "label": None,
            "unit": None,
            "pixel_p1": None,
            "pixel_p2": None,
            "value_1": None,
            "value_2": None,
            "scale": "linear",
        },
    }


def extract_figures(
    pdf_path: Path,
    output_dir: Path | None = None,
    *,
    parsed_document: dict[str, Any] | None = None,
    paper_id: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    only_relevant: bool = True,
) -> list[dict[str, Any]]:
    """Extract target electrochemical curve figures and write WebPlotDigitizer prep manifests."""
    config = load_figure_config(config_path)
    target_dir = ensure_outside_git(output_dir or config.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    doc_data = parsed_document or parse_document(
        pdf_path, backend="pymupdf", config_path=config_path
    )
    captions = doc_data.get("figure_captions") or []
    prefix = _sanitize_id(paper_id or pdf_path.stem)

    prepared: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as pdf_doc:
        for idx, cap_entry in enumerate(captions, start=1):
            caption = str(cap_entry.get("caption") or "")
            figure_id = str(cap_entry.get("figure_id") or f"Figure_{idx}")
            page_no = cap_entry.get("page_number")
            classification = classify_figure_caption(caption, config=config)

            if only_relevant and not classification["is_relevant"]:
                continue

            if not isinstance(page_no, int) or page_no < 1 or page_no > len(pdf_doc):
                continue

            page = pdf_doc[page_no - 1]
            fig_slug = f"{prefix}_{_sanitize_id(figure_id)}_p{page_no}"

            # Extract embedded raster images if present; otherwise render full vector page
            image_paths: list[str] = []
            embedded_images = page.get_images(full=True)
            for img_idx, img_info in enumerate(embedded_images, start=1):
                xref = img_info[0]
                extracted = pdf_doc.extract_image(xref)
                ext = extracted.get("ext", "png")
                img_file = target_dir / f"{fig_slug}_img{img_idx}.{ext}"
                img_file.write_bytes(extracted["image"])
                image_paths.append(str(img_file))

            render_file = target_dir / f"{fig_slug}_page.png"
            pix = page.get_pixmap(dpi=config.render_dpi)
            pix.save(render_file)
            primary_image = image_paths[0] if image_paths else str(render_file)

            manifest = {
                "paper_id": paper_id,
                "figure_id": figure_id,
                "page_number": page_no,
                "caption": caption,
                "figure_types": classification["figure_types"],
                "matched_keywords": classification["matched_keywords"],
                "original_figure_path": primary_image,
                "page_render_path": str(render_file),
                "embedded_image_paths": image_paths,
                "axis_units": {"x_unit": None, "y_unit": None},
                "axis_calibration": _empty_axis_calibration(),
                "digitized_points": [],
                "calculation_method": "pending_webplotdigitizer",
                "verification_status": "pending",
                "instructions": (
                    "Load original_figure_path or page_render_path into WebPlotDigitizer, "
                    "calibrate X/Y axes with units, export CSV, and import via "
                    "import_webplotdigitizer_csv()."
                ),
            }
            manifest_path = target_dir / f"{fig_slug}_wpd_prep.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            manifest["manifest_path"] = str(manifest_path)
            prepared.append(manifest)

    return prepared


def import_webplotdigitizer_csv(
    csv_path: Path,
    *,
    db_path: Path,
    paper_id: str,
    figure_id: str,
    original_figure_path: str,
    x_axis_unit: str,
    y_axis_unit: str,
    axis_calibration: dict[str, Any],
    page_number: int | None = None,
    caption: str | None = None,
    figure_types: Sequence[str] = (),
    calculation_method: str = "webplotdigitizer_manual",
) -> str:
    """Load digitized X/Y points exported from WebPlotDigitizer without fabricating values."""
    points: list[dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                x_val = float(row[0].strip())
                y_val = float(row[1].strip())
            except ValueError:
                continue
            points.append({"x": x_val, "y": y_val})

    if not points:
        raise ValueError(f"No numeric digitized points found in {csv_path}")

    return save_digitized_figure(
        db_path,
        paper_id=paper_id,
        figure_id=figure_id,
        original_figure_path=original_figure_path,
        page_number=page_number,
        caption=caption,
        figure_types=figure_types,
        x_axis_unit=x_axis_unit,
        y_axis_unit=y_axis_unit,
        axis_calibration=axis_calibration,
        digitized_points=points,
        calculation_method=calculation_method,
        verification_status="pending",
    )
