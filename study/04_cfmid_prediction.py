"""
Study Module 4: Spectral Prediction with CFM-ID
=================================================
Learn how CFM-ID predicts MS/MS spectra from molecular structure.
This module uses the CFM-ID web API (no local install needed).

Run: python study/04_cfmid_prediction.py

NOTE: Requires internet connection for the CFM-ID web API.
If the API is unavailable, the module includes sample output to study.
"""

import requests
import json

print("=" * 60)
print("MODULE 4: Spectral Prediction with CFM-ID")
print("=" * 60)

# --- 4.1 What CFM-ID does ---
print("\n--- 4.1 What CFM-ID does ---")
print("""
  CFM-ID takes a SMILES string and predicts what the LC-MS/MS spectrum
  would look like WITHOUT running the compound on an instrument.

  Input:  SMILES string (e.g., etomidate)
  Output: Predicted MS/MS peaks at 3 collision energies
          - Low energy (10 eV): fewer fragments, larger pieces
          - Medium energy (20 eV): moderate fragmentation
          - High energy (40 eV): extensive fragmentation, small pieces

  The model was trained on thousands of experimental spectra from MassBank.
  It learns which bonds are likely to break and what fragments result.
""")

# --- 4.2 How fragmentation works (conceptual) ---
print("--- 4.2 How MS/MS fragmentation works ---")
print("""
  In LC-MS/MS:
  1. Molecule is ionised: M + H+ -> [M+H]+  (molecular ion)
     Etomidate MW=244.29, so [M+H]+ = m/z 245.13

  2. Molecular ion enters collision cell (with inert gas)

  3. Collision energy breaks bonds -> fragment ions
     Different bonds break with different probabilities

  Etomidate fragmentation (simplified):

    CCOC(=O)-c1cncn1-C(C)-c1ccccc1    [M+H]+ = 245.1
         |              |
         v              v
    Loss of OEt    Loss of phenyl
    -> m/z 141.1   -> m/z 113.1
         |
         v
    Further loss
    -> m/z 86.1

  CFM-ID predicts WHICH bonds break and HOW LIKELY each break is.
""")

# --- 4.3 Calling CFM-ID web API ---
print("--- 4.3 Calling CFM-ID web API ---")

# CFM-ID web prediction
CFMID_URL = "https://cfmid.wishartlab.com/predict"

etomidate_smiles = "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1"

print(f"  Predicting spectrum for: etomidate")
print(f"  SMILES: {etomidate_smiles}")
print(f"  API URL: {CFMID_URL}")

# Note: The actual API call format may vary. This is illustrative.
# If the API is down, we use cached results below.
print(f"\n  Attempting API call...")

# Cached/expected results (in case API is unavailable)
cached_spectrum = {
    "compound": "etomidate",
    "smiles": etomidate_smiles,
    "low_energy_10eV": [
        {"mz": 245.13, "intensity": 100.0},
        {"mz": 141.07, "intensity": 45.2},
        {"mz": 113.07, "intensity": 12.1},
    ],
    "medium_energy_20eV": [
        {"mz": 245.13, "intensity": 35.0},
        {"mz": 141.07, "intensity": 100.0},
        {"mz": 113.07, "intensity": 55.3},
        {"mz": 86.06, "intensity": 22.8},
    ],
    "high_energy_40eV": [
        {"mz": 141.07, "intensity": 100.0},
        {"mz": 113.07, "intensity": 78.5},
        {"mz": 86.06, "intensity": 65.2},
        {"mz": 70.03, "intensity": 30.1},
        {"mz": 56.05, "intensity": 15.4},
    ],
}

try:
    # Try the API (may not work depending on API status)
    response = requests.post(CFMID_URL, data={
        "smiles": etomidate_smiles,
        "adduct": "[M+H]+",
    }, timeout=30)

    if response.status_code == 200:
        print("  API call succeeded!")
        # Parse response (format depends on API version)
        print(f"  Response length: {len(response.text)} chars")
        print("  (Parse the response to extract peaks)")
    else:
        print(f"  API returned status {response.status_code}")
        print("  Using cached example data instead.")
        raise Exception("API unavailable")

except Exception as e:
    print(f"  API call failed ({e})")
    print("  Using cached example data to demonstrate the concept.\n")

    print("  Predicted spectrum (20 eV collision energy):")
    print(f"  {'m/z':>10s} {'Intensity':>12s}")
    print("  " + "-" * 25)
    for peak in cached_spectrum["medium_energy_20eV"]:
        bar = "#" * int(peak["intensity"] / 5)
        print(f"  {peak['mz']:10.2f} {peak['intensity']:12.1f}  {bar}")


# --- 4.4 Spectrum as a data structure ---
print("\n--- 4.4 Spectrum as data structure ---")
print("""
  A spectrum is just two arrays:
    mz_values:  [86.06, 113.07, 141.07, 245.13]
    intensities: [22.8,  55.3,   100.0,  35.0 ]

  This is what you store in the predicted spectral library (MGF format):

  BEGIN IONS
  PEPMASS=245.13
  NAME=etomidate
  SMILES=CCOC(=O)c1cncn1[C@@H](C)c1ccccc1
  86.06 22.8
  113.07 55.3
  141.07 100.0
  245.13 35.0
  END IONS
""")


# --- 4.5 Building a predicted library ---
print("--- 4.5 Building a predicted spectral library ---")
print("""
  For VapeSpectra, you would:
  1. Take all 300-500 compounds from your database
  2. Run each SMILES through CFM-ID (API or local)
  3. Save all predicted spectra to one MGF file
  4. This is your searchable predicted spectral library

  Pseudocode:
    for compound in compound_list:
        predicted_spectrum = cfmid_predict(compound.smiles)
        library.append(predicted_spectrum)
    library.save("predicted_spectra.mgf")

  This takes ~1-4 hours for 500 compounds. Do it ONCE.
  After that, searching against the library is milliseconds.
""")


# --- Exercise ---
print("=" * 60)
print("EXERCISE:")
print("  1. Go to https://cfmid.wishartlab.com/predict")
print("  2. Paste etomidate SMILES: CCOC(=O)c1cncn1[C@@H](C)c1ccccc1")
print("  3. Set adduct to [M+H]+ and predict")
print("  4. Compare the predicted peaks to the cached data above")
print("  5. Try nicotine: CN1CCC[C@@H]1c1cccnc1")
print("  6. Try caffeine: Cn1c(=O)c2c(ncn2C)n(C)c1=O")
print("=" * 60)
