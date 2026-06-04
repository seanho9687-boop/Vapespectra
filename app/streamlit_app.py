"""
VapeSpectra - Streamlit Web Application
========================================
Analyst-facing interface for unknown compound identification.

Run: streamlit run app/streamlit_app.py
"""

import streamlit as st
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from spectral_matcher import Spectrum, SpectralLibrary
from risk_scorer import RiskScorer, format_risk_report
from data_collection import load_compound_csv, compute_rdkit_descriptors


def init_demo_library():
    """Initialise a demo spectral library and risk scorer."""
    # Demo predicted spectra (replace with CFM-ID predictions)
    library = SpectralLibrary()

    demo_spectra = [
        ("etomidate", "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1",
         [86.0, 113.1, 141.3, 245.1], [228, 352, 785, 1000]),
        ("nicotine", "CN1CCC[C@@H]1c1cccnc1",
         [84.1, 106.1, 117.1, 130.1, 163.1], [120, 250, 450, 1000, 300]),
        ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
         [69.0, 109.1, 137.1, 138.1, 195.1], [350, 500, 800, 200, 1000]),
        ("JWH-018", "CCCCCn1cc(C(=O)c2cccc3ccccc23)c2ccccc21",
         [127.1, 155.1, 214.1, 284.1, 342.2], [200, 400, 1000, 800, 600]),
    ]

    for name, smiles, mz, intensities in demo_spectra:
        library.add_spectrum(Spectrum(
            mz=np.array(mz),
            intensities=np.array(intensities),
            metadata={"name": name, "smiles": smiles},
        ))

    # Train risk scorer
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "starter_compounds.csv")
    scorer = RiskScorer()
    if os.path.exists(csv_path):
        compounds = load_compound_csv(csv_path)
        scorer.train(compounds)

    return library, scorer


def parse_peak_list(text: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse a peak list from text input.

    Accepts formats:
        m/z intensity
        86.1 320
        113.1 450

    Returns:
        (mz_array, intensity_array) or None if parsing fails
    """
    mz_list = []
    int_list = []

    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("m/z"):
            continue
        parts = line.replace("\t", " ").split()
        if len(parts) >= 2:
            try:
                mz_list.append(float(parts[0]))
                int_list.append(float(parts[1]))
            except ValueError:
                continue

    if not mz_list:
        return None

    return np.array(mz_list), np.array(int_list)


# --- Streamlit App ---

st.set_page_config(page_title="VapeSpectra", page_icon="🔬", layout="wide")

st.title("VapeSpectra")
st.markdown("**Predictive MS/MS Matching & Risk Assessment for Unknown Vape Compounds**")
st.markdown("---")

# Initialise library
if "library" not in st.session_state:
    st.session_state.library, st.session_state.scorer = init_demo_library()

library = st.session_state.library
scorer = st.session_state.scorer

# --- Input ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input: Unknown Spectrum")
    st.markdown("Paste your MS/MS peak list (m/z and intensity, one peak per line):")

    peak_input = st.text_area(
        "Peak list",
        value="86.1\t320\n113.1\t450\n141.1\t999\n245.1\t180",
        height=200,
        label_visibility="collapsed",
    )

    tolerance = st.slider("m/z tolerance (Da)", 0.1, 2.0, 0.5, 0.1)

    analyse_btn = st.button("Analyse", type="primary", use_container_width=True)

with col2:
    st.subheader("Spectral Library")
    st.metric("Compounds in library", len(library))
    st.info(
        "Demo library with 4 predicted spectra. "
        "Full version will contain 300-500 CFM-ID predicted spectra."
    )

# --- Results ---
if analyse_btn:
    parsed = parse_peak_list(peak_input)

    if parsed is None:
        st.error("Could not parse peak list. Enter m/z and intensity pairs, one per line.")
    else:
        mz, intensities = parsed
        query = Spectrum(mz=mz, intensities=intensities)

        st.markdown("---")
        st.subheader("Results")

        # Spectral matching
        results = library.search(query, tolerance=tolerance, top_n=10)

        if not results:
            st.warning("No matches found in the library.")
        else:
            # Results table
            for i, r in enumerate(results):
                smiles = r.get("smiles", "")
                report = scorer.score_compound(
                    smiles,
                    spectral_score=r["score"],
                    compound_name=r["name"],
                )

                if report is None:
                    continue

                risk_color = {"HIGH": "red", "MODERATE": "orange", "LOW": "green"}
                color = risk_color.get(report.risk_level, "gray")

                with st.expander(
                    f"**#{i+1} {r['name']}** — "
                    f"Spectral: {r['score']:.0%} | "
                    f"Psychoactive: {report.psychoactivity_prob:.0%} | "
                    f"Risk: :{color}[{report.risk_level}]",
                    expanded=(i == 0),
                ):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("Spectral Match", f"{r['score']:.0%}")
                        st.metric("Peaks Matched", f"{r['n_matched_peaks']}/{r['n_query_peaks']}")
                    with c2:
                        st.metric("Psychoactivity", f"{report.psychoactivity_prob:.0%}")
                        st.metric("Combined Score", f"{report.combined_score:.3f}")
                    with c3:
                        st.metric("MW", f"{report.mw:.1f}")
                        st.metric("logP", f"{report.logp:.2f}")

                    st.markdown(f"**Nearest scheduled drug:** {report.nearest_scheduled_drug} "
                                f"(Tanimoto={report.nearest_scheduled_tanimoto:.3f})")
                    st.markdown(f"**Drug class:** {report.drug_class_prediction}")
                    st.markdown(f"**Vapeable:** {'Yes' if report.vapeable else 'No'}")
                    st.code(f"SMILES: {report.smiles}")

# --- Footer ---
st.markdown("---")
st.caption(
    "VapeSpectra v0.1 | Predictions are candidate leads, not legally defensible identifications. "
    "Confirm with reference standard analysis."
)
