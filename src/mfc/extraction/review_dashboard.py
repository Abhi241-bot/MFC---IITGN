"""Streamlit human verification dashboard for auditing and approving extracted records."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mfc.extraction.database import (
    ALLOWED_SCREENING_STATUSES,
    ALLOWED_VERIFICATION_STATUSES,
    edit_experiment_metadata,
    edit_measurement_value,
    export_prisma_candidates,
    export_verified_observations,
    get_pipeline_overview,
    initialize_database,
    list_digitized_figures,
    list_experiments,
    list_papers,
    list_unresolved_issues,
    list_verification_records,
    review_experiment,
    review_measurement,
    set_paper_lab_group,
    update_paper_screening,
)

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_dashboard_paths(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Path]:
    """Load SQLite DB, PRISMA log, and verified export paths from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    processed_dir = Path(paths["data_processed"])
    return {
        "sqlite_db": Path(paths["sqlite_db"]),
        "prisma_log": Path(paths["prisma_log"]),
        "verified_csv": processed_dir / "verified_observations.csv",
        "verified_parquet": processed_dir / "verified_observations.parquet",
    }


def build_evidence_dataframe(measurements: list[dict[str, Any]]) -> pd.DataFrame:
    """Format extracted measurements with source provenance for side-by-side comparison."""
    rows = []
    for m in measurements:
        rows.append(
            {
                "measurement_id": m["measurement_id"],
                "parameter": m["parameter_name"],
                "raw_value": m["raw_value"],
                "raw_unit": m["raw_unit"],
                "harmonized_value": m["harmonized_value"],
                "harmonized_unit": m["harmonized_unit"],
                "reported": bool(m["reported"]),
                "method": m["extraction_method"],
                "page": m.get("page_number"),
                "location": m.get("source_location"),
                "table_fig": m.get("table_or_figure_id"),
                "source_text": m.get("source_text"),
                "confidence": m.get("extraction_confidence"),
                "flagged": bool(m.get("is_flagged")),
                "flag_reason": m.get("flag_reason"),
                "status": m["verification_status"],
            }
        )
    return pd.DataFrame(rows)


def _render_overview_sidebar(db_path: Path, paths: dict[str, Path]) -> str:
    import streamlit as st

    st.sidebar.title("MFC Verification Gate")
    reviewer = st.sidebar.text_input("Reviewer name", value="researcher").strip() or "researcher"

    overview = get_pipeline_overview(db_path)
    st.sidebar.metric("Discovered Papers", overview["total_papers"])
    st.sidebar.metric(
        "Approved Experiments",
        overview["experiment_counts"].get("approved", 0),
    )
    st.sidebar.metric(
        "Approved Measurements",
        overview["measurement_counts"].get("approved", 0),
    )
    st.sidebar.metric("Flagged Measurements", overview["flagged_measurements"])

    st.sidebar.divider()
    st.sidebar.subheader("Verified Dataset Export")
    st.sidebar.caption(
        "Only approved experiments and measurements from papers screened as 'included' "
        "enter final exports."
    )
    if st.sidebar.button("Export Approved Observations (CSV & Parquet)"):
        df = export_verified_observations(
            db_path,
            csv_path=paths["verified_csv"],
            parquet_path=paths["verified_parquet"],
        )
        export_prisma_candidates(db_path, paths["prisma_log"])
        st.sidebar.success(
            f"Exported {len(df)} approved rows to {paths['verified_csv']} and Parquet."
        )

    return reviewer


def _render_papers_tab(db_path: Path, reviewer: str) -> None:
    import streamlit as st

    st.subheader("Discovered Papers & Extraction Status")
    papers = list_papers(db_path)
    if not papers:
        st.info("No papers found in SQLite database yet.")
        return

    screen_filter = st.multiselect(
        "Filter by screening status",
        options=sorted(ALLOWED_SCREENING_STATUSES),
        default=[],
    )
    filtered = [
        p for p in papers if not screen_filter or p["screening_status"] in screen_filter
    ]
    if not filtered:
        st.info("No papers match the selected screening status filter.")
        return

    summary_df = pd.DataFrame(
        [
            {
                "paper_id": p["paper_id"],
                "title": p["title"],
                "year": p["publication_year"],
                "journal": p["journal"],
                "open_access": p["is_open_access"],
                "sources": ", ".join(p["source_apis"]),
                "screening_status": p["screening_status"],
                "lab_group": p.get("lab_group"),
                "pdf_status": p["pdf_status"],
            }
            for p in filtered
        ]
    )
    st.dataframe(summary_df, width="stretch", hide_index=True)

    selected_id = st.selectbox(
        "Inspect & screen paper",
        options=[p["paper_id"] for p in filtered],
        key="paper_select",
    )
    selected = next((p for p in filtered if p["paper_id"] == selected_id), None)
    if selected is None:
        return
    with st.expander("Metadata, Abstract & PDF Provenance", expanded=True):
        st.markdown(f"**Title:** {selected['title']}")
        st.markdown(
            f"**DOI:** `{selected['doi']}` | **Year:** {selected['publication_year']} | "
            f"**Journal:** {selected['journal']}"
        )
        st.markdown(f"**Authors:** {', '.join(selected['authors']) or 'N/A'}")
        st.markdown(f"**Landing URL:** {selected['landing_url'] or 'N/A'}")
        st.markdown(
            f"**PDF Status:** `{selected['pdf_status']}` | "
            f"**Path:** `{selected['pdf_local_path']}`"
        )
        st.write(selected["abstract"] or "_No abstract stored._")

        c1, c2, c3 = st.columns(3)
        new_status = c1.selectbox(
            "Screening status",
            options=sorted(ALLOWED_SCREENING_STATUSES),
            index=sorted(ALLOWED_SCREENING_STATUSES).index(selected["screening_status"]),
            key=f"screen_{selected_id}",
        )
        reason = c2.text_input(
            "Exclusion reason (if excluded)",
            value=selected.get("exclusion_reason") or "",
            key=f"reason_{selected_id}",
        )
        comment = c3.text_input("Screening note", value="", key=f"note_{selected_id}")
        if st.button("Save Screening Decision", key=f"save_screen_{selected_id}"):
            update_paper_screening(
                db_path,
                selected_id,
                new_status,
                reviewer=reviewer,
                exclusion_reason=reason.strip() or None,
                comment=comment.strip() or None,
            )
            st.success(f"Updated {selected_id} -> {new_status}")
            st.rerun()

        st.markdown(
            "**Lab group** (corresponding author surname + institution, e.g. "
            "`Logan-PennState`). Enter by hand from the paper; used for lab-grouped CV. "
            "Use the same key for every paper from the same lab."
        )
        l1, l2 = st.columns([2, 1])
        lab_value = l1.text_input(
            "lab_group",
            value=selected.get("lab_group") or "",
            key=f"lab_{selected_id}",
        )
        if l2.button("Save Lab Group", key=f"save_lab_{selected_id}"):
            set_paper_lab_group(
                db_path, selected_id, lab_value, reviewer=reviewer
            )
            st.success(f"lab_group for {selected_id} -> {lab_value.strip() or 'unset'}")
            st.rerun()


def _render_experiments_tab(db_path: Path, reviewer: str) -> None:
    import streamlit as st

    st.subheader("Extracted Experiments & Source Evidence")
    experiments = list_experiments(db_path)
    if not experiments:
        st.info("No extracted experiments found yet.")
        return

    exp_options = {
        f"{e['experiment_id']} | {e.get('experiment_label') or ''} [{e['verification_status']}]": e
        for e in experiments
    }
    choice = st.selectbox("Select experiment", options=list(exp_options.keys()), key="exp_select")
    if not choice or choice not in exp_options:
        return
    exp = exp_options[choice]
    exp_id = exp["experiment_id"]

    st.markdown(
        f"**Paper:** `{exp['paper_id']}` | **Status:** `{exp['verification_status']}` | "
        f"**Pmax basis:** `{exp.get('pmax_basis')}` | "
        f"**Method:** `{exp.get('pmax_measurement_method')}`"
    )
    if exp.get("notes"):
        st.warning(exp["notes"])

    # Edit experiment-level descriptors & approve/reject experiment
    with st.expander("Edit Experiment Metadata & Approve/Reject Experiment"):
        c1, c2, c3 = st.columns(3)
        new_label = c1.text_input(
            "Label", value=exp.get("experiment_label") or "", key=f"lbl_{exp_id}"
        )
        new_config = c2.text_input(
            "Reactor configuration",
            value=exp.get("reactor_configuration") or "",
            key=f"cfg_{exp_id}",
        )
        new_sub = c3.text_input("Substrate", value=exp.get("substrate") or "", key=f"sub_{exp_id}")

        c4, c5, c6 = st.columns(3)
        new_anode = c4.text_input(
            "Anode material", value=exp.get("anode_material") or "", key=f"an_{exp_id}"
        )
        new_cathode = c5.text_input(
            "Cathode material", value=exp.get("cathode_material") or "", key=f"ca_{exp_id}"
        )
        basis_opts = ["<unset>", "anode_area", "cathode_area", "reactor_volume"]
        cur_basis_idx = (
            basis_opts.index(exp["pmax_basis"]) if exp.get("pmax_basis") in basis_opts else 0
        )
        new_basis = c6.selectbox(
            "Pmax basis", options=basis_opts, index=cur_basis_idx, key=f"bas_{exp_id}"
        )
        exp_comment = st.text_input("Reviewer comment", value="", key=f"exp_cmt_{exp_id}")

        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Save Metadata Edit", key=f"save_exp_meta_{exp_id}"):
            edit_experiment_metadata(
                db_path,
                exp_id,
                reviewer=reviewer,
                experiment_label=new_label.strip() or None,
                reactor_configuration=new_config.strip() or None,
                substrate=new_sub.strip() or None,
                anode_material=new_anode.strip() or None,
                cathode_material=new_cathode.strip() or None,
                pmax_basis=None if new_basis == "<unset>" else new_basis,
                comment=exp_comment.strip() or None,
            )
            st.success("Experiment metadata updated with audit log.")
            st.rerun()
        if b2.button("Approve Experiment", key=f"app_exp_{exp_id}"):
            review_experiment(
                db_path, exp_id, "approved", reviewer=reviewer, comment=exp_comment or None
            )
            st.success("Experiment approved.")
            st.rerun()
        if b3.button("Needs Review", key=f"nr_exp_{exp_id}"):
            review_experiment(
                db_path, exp_id, "needs_review", reviewer=reviewer, comment=exp_comment or None
            )
            st.warning("Experiment marked needs_review.")
            st.rerun()
        if b4.button("Reject Experiment", key=f"rej_exp_{exp_id}"):
            review_experiment(
                db_path, exp_id, "rejected", reviewer=reviewer, comment=exp_comment or None
            )
            st.error("Experiment rejected.")
            st.rerun()

    st.markdown("#### Measurements vs. Source Evidence")
    ev_df = build_evidence_dataframe(exp["measurements"])
    st.dataframe(ev_df, width="stretch", hide_index=True)

    # Measurement edit + approval control
    meas_by_param = {m["parameter_name"]: m for m in exp["measurements"]}
    if meas_by_param:
        param_choice = st.selectbox(
            "Select measurement to verify or edit",
            options=list(meas_by_param.keys()),
            key=f"meas_sel_{exp_id}",
        )
        m = meas_by_param[param_choice]
        mid = m["measurement_id"]
        st.info(
            f"**Evidence ({m.get('source_location') or 'unknown'} | "
            f"Page {m.get('page_number')} | {m.get('table_or_figure_id') or 'N/A'}):** "
            f"{m.get('source_text') or 'No quote recorded.'}"
        )
        if m.get("flag_reason"):
            st.warning(f"Flag reason: {m['flag_reason']}")

        mc1, mc2, mc3, mc4 = st.columns(4)
        edit_raw = mc1.text_input("Raw value", value=m.get("raw_value") or "", key=f"rv_{mid}")
        edit_num_str = mc2.text_input(
            "Raw numeric",
            value="" if m.get("raw_numeric") is None else str(m["raw_numeric"]),
            key=f"rn_{mid}",
        )
        edit_unit = mc3.text_input("Raw unit", value=m.get("raw_unit") or "", key=f"ru_{mid}")
        edit_reported = mc4.checkbox("Reported", value=bool(m["reported"]), key=f"rep_{mid}")
        m_comment = st.text_input("Measurement review note", value="", key=f"m_cmt_{mid}")

        mb1, mb2, mb3, mb4 = st.columns(4)
        if mb1.button("Save Value Edit", key=f"save_m_{mid}"):
            try:
                parsed_num = float(edit_num_str) if edit_num_str.strip() else None
            except ValueError:
                st.error("Raw numeric must be a valid number or blank.")
                return
            edit_measurement_value(
                db_path,
                mid,
                reviewer=reviewer,
                raw_value=edit_raw.strip() or None,
                raw_numeric=parsed_num,
                raw_unit=edit_unit.strip() or None,
                reported=edit_reported,
                comment=m_comment.strip() or None,
            )
            st.success("Measurement edited and logged; status reset to pending for approval.")
            st.rerun()
        if mb2.button("Approve Measurement", key=f"app_m_{mid}"):
            review_measurement(
                db_path,
                mid,
                "approved",
                reviewer=reviewer,
                comment=m_comment or None,
                clear_flag=True,
            )
            st.success("Measurement approved.")
            st.rerun()
        if mb3.button("Flag Needs Review", key=f"nr_m_{mid}"):
            review_measurement(
                db_path, mid, "needs_review", reviewer=reviewer, comment=m_comment or None
            )
            st.warning("Measurement marked needs_review.")
            st.rerun()
        if mb4.button("Reject Measurement", key=f"rej_m_{mid}"):
            review_measurement(
                db_path, mid, "rejected", reviewer=reviewer, comment=m_comment or None
            )
            st.error("Measurement rejected.")
            st.rerun()


def _render_issues_tab(db_path: Path) -> None:
    import streamlit as st

    st.subheader("Unresolved Extraction & Screening Issues")
    issues = list_unresolved_issues(db_path)

    st.markdown(f"**Unresolved Measurements ({len(issues['measurements'])}):**")
    if issues["measurements"]:
        st.dataframe(pd.DataFrame(issues["measurements"]), width="stretch", hide_index=True)

    st.markdown(f"**Unverified Experiments ({len(issues['experiments'])}):**")
    if issues["experiments"]:
        st.dataframe(pd.DataFrame(issues["experiments"]), width="stretch", hide_index=True)

    st.markdown(f"**Pending / Restricted Papers ({len(issues['papers'])}):**")
    if issues["papers"]:
        st.dataframe(pd.DataFrame(issues["papers"]), width="stretch", hide_index=True)

    figs = list_digitized_figures(db_path)
    pending_figs = [f for f in figs if f["verification_status"] in {"pending", "needs_review"}]
    st.markdown(f"**Pending Digitized Figures ({len(pending_figs)}):**")
    if pending_figs:
        st.dataframe(pd.DataFrame(pending_figs), width="stretch", hide_index=True)


def _render_audit_tab(db_path: Path) -> None:
    import streamlit as st

    st.subheader("Verification & Edit Audit Log")
    records = list_verification_records(db_path, limit=200)
    if not records:
        st.info("No human verification actions recorded yet.")
        return
    st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)


def render_dashboard(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Render the Streamlit MFC literature & extraction verification dashboard."""
    import streamlit as st

    st.set_page_config(page_title="MFC-PINN Verification Dashboard", layout="wide")
    st.title("MFC Literature Extraction — Human Verification Dashboard")

    paths = load_dashboard_paths(config_path)
    db_path = paths["sqlite_db"]
    initialize_database(db_path)

    reviewer = _render_overview_sidebar(db_path, paths)

    tab_papers, tab_exp, tab_issues, tab_audit = st.tabs(
        [
            "1. Discovered Papers",
            "2. Experiments & Evidence",
            "3. Unresolved Issues",
            "4. Audit Trail",
        ]
    )
    with tab_papers:
        _render_papers_tab(db_path, reviewer)
    with tab_exp:
        _render_experiments_tab(db_path, reviewer)
    with tab_issues:
        _render_issues_tab(db_path)
    with tab_audit:
        _render_audit_tab(db_path)

    # Keep export guard visible
    _ = ALLOWED_VERIFICATION_STATUSES


def launch_dashboard(config_path: Path = DEFAULT_CONFIG_PATH) -> int:
    """Launch the Streamlit verification dashboard process."""
    script_path = Path(__file__).resolve()
    cmd = [sys.executable, "-m", "streamlit", "run", str(script_path), "--", str(config_path)]
    return subprocess.call(cmd)


if __name__ == "__main__":
    cfg_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    render_dashboard(cfg_arg)
