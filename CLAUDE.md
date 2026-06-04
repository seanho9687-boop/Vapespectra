# CLAUDE.md - VapeSpectra

## Project
VapeSpectra: Predictive MS/MS Spectral Matching & Risk Assessment for Unknown Vape Compounds.
Built for HTX CBRNE internship. Combines CFM-ID spectral prediction with psychoactivity
risk scoring to identify unknown compounds in seized vape products.

## Structure
- `study/` — 7 learning modules (01-07), run sequentially to learn RDKit + cheminformatics
- `src/` — core library: data_collection, spectral_matcher, risk_scorer
- `app/` — Streamlit web interface
- `data/` — compound CSV database (starter_compounds.csv)
- `models/` — trained RF classifier (gitignored, regenerated)
- `spectra/` — predicted MGF spectral library (gitignored, regenerated)
- `notebooks/` — Jupyter analysis notebooks
- `tests/` — unit tests

## How to run
- **Study modules:** `python study/01_smiles_and_molecules.py` (run in order)
- **Streamlit app:** `streamlit run app/streamlit_app.py`
- **Tests:** `python -m pytest tests/`

## Dependencies
- RDKit, matchms, scikit-learn, numpy, pandas, matplotlib, seaborn, streamlit, fpdf2
- Install: `pip install -r requirements.txt`
- Python 3.10+ (RDKit requires 3.10+)

## Key design decisions
- LC-MS/MS focus only (matches lab workflow). GC-MS EI is a v2 stretch goal.
- CFM-ID predicts spectra from SMILES (pre-computed, stored in MGF).
- Cosine similarity for spectral matching (via matchms or custom implementation).
- Random Forest for psychoactivity classification (fingerprints + descriptors).
- Risk level = weighted combination: 50% spectral + 30% psychoactivity + 20% structural similarity.
- Recall > precision for enforcement context (missing a drug is worse than a false alarm).
