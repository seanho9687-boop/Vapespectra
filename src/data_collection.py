"""
VapeSpectra - Data Collection Module
=====================================
Fetches compound data from PubChem and computes molecular descriptors via RDKit.
"""

import requests
import time
import csv
import os
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors

# PubChem PUG-REST base URL
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def fetch_pubchem_properties(cid: int) -> dict | None:
    """Fetch physicochemical properties for a compound from PubChem.

    Args:
        cid: PubChem Compound ID

    Returns:
        dict with properties or None if request fails
    """
    properties = "MolecularWeight,XLogP,TPSA,CanonicalSMILES,MolecularFormula,IUPACName"
    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/{properties}/JSON"

    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            props = data["PropertyTable"]["Properties"][0]
            return {
                "cid": cid,
                "smiles": props.get("CanonicalSMILES"),
                "mw": props.get("MolecularWeight"),
                "logp": props.get("XLogP"),
                "tpsa": props.get("TPSA"),
                "formula": props.get("MolecularFormula"),
                "iupac_name": props.get("IUPACName"),
            }
        return None
    except requests.RequestException:
        return None


def fetch_pubchem_by_name(name: str) -> dict | None:
    """Fetch compound data from PubChem by compound name.

    Args:
        name: compound name (e.g., "etomidate")

    Returns:
        dict with CID and SMILES, or None
    """
    url = f"{PUBCHEM_BASE}/compound/name/{name}/property/CanonicalSMILES,MolecularWeight/JSON"

    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            props = data["PropertyTable"]["Properties"][0]
            return {
                "cid": props.get("CID"),
                "smiles": props.get("CanonicalSMILES"),
                "mw": props.get("MolecularWeight"),
            }
        return None
    except requests.RequestException:
        return None


def compute_rdkit_descriptors(smiles: str) -> dict | None:
    """Compute molecular descriptors from a SMILES string using RDKit.

    Args:
        smiles: canonical SMILES string

    Returns:
        dict of descriptor name -> value, or None if SMILES is invalid
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return {
        "mw": Descriptors.MolWt(mol),
        "logp": Descriptors.MolLogP(mol),
        "tpsa": Descriptors.TPSA(mol),
        "num_aromatic_rings": Descriptors.NumAromaticRings(mol),
        "num_rings": Descriptors.RingCount(mol),
        "num_rotatable_bonds": Descriptors.NumRotatableBonds(mol),
        "num_h_donors": Descriptors.NumHDonors(mol),
        "num_h_acceptors": Descriptors.NumHAcceptors(mol),
        "fraction_csp3": Descriptors.FractionCSP3(mol),
        "heavy_atom_count": Descriptors.HeavyAtomCount(mol),
        "num_heteroatoms": Descriptors.NumHeteroatoms(mol),
        "num_valence_electrons": Descriptors.NumValenceElectrons(mol),
    }


def compute_morgan_fingerprint(smiles: str, radius: int = 2,
                                n_bits: int = 2048) -> np.ndarray | None:
    """Compute Morgan fingerprint as a numpy array.

    Args:
        smiles: canonical SMILES
        radius: fingerprint radius (2 = ECFP4)
        n_bits: fingerprint length

    Returns:
        numpy array of shape (n_bits,) or None if SMILES is invalid
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, n_bits)
    arr = np.zeros(n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def assess_vapeability(smiles: str) -> dict:
    """Assess whether a compound is likely vapeable based on physicochemical properties.

    Criteria:
    - Boiling point < 350C (approximated by MW < 500)
    - logP between 1 and 5 (lipophilic enough for e-liquid, absorbs in lungs)
    - TPSA < 90 (can cross membranes)

    Args:
        smiles: canonical SMILES

    Returns:
        dict with vapeability assessment
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"vapeable": False, "reason": "Invalid SMILES"}

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)

    reasons = []
    if mw >= 500:
        reasons.append(f"MW too high ({mw:.0f} >= 500)")
    if logp < 1:
        reasons.append(f"logP too low ({logp:.2f} < 1, too hydrophilic)")
    if logp > 5:
        reasons.append(f"logP too high ({logp:.2f} > 5, too lipophilic)")
    if tpsa >= 90:
        reasons.append(f"TPSA too high ({tpsa:.1f} >= 90, poor membrane permeability)")

    return {
        "vapeable": len(reasons) == 0,
        "mw": mw,
        "logp": logp,
        "tpsa": tpsa,
        "reasons": reasons if reasons else ["Meets all vapeability criteria"],
    }


def load_compound_csv(filepath: str) -> list[dict]:
    """Load compound database from CSV.

    Args:
        filepath: path to compounds CSV

    Returns:
        list of compound dicts
    """
    compounds = []
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            compounds.append(row)
    return compounds


def enrich_compounds(compounds: list[dict], delay: float = 0.3) -> list[dict]:
    """Enrich compound list with PubChem data and RDKit descriptors.

    Args:
        compounds: list of dicts with at least 'smiles' key
        delay: seconds between PubChem API calls (rate limiting)

    Returns:
        enriched compound list
    """
    enriched = []
    for i, comp in enumerate(compounds):
        smiles = comp.get("smiles", "")
        name = comp.get("compound_name", f"compound_{i}")

        # Compute RDKit descriptors
        descriptors = compute_rdkit_descriptors(smiles)
        if descriptors is None:
            print(f"  WARNING: Could not parse SMILES for {name}")
            continue

        # Compute fingerprint
        fp = compute_morgan_fingerprint(smiles)

        # Assess vapeability
        vape = assess_vapeability(smiles)

        enriched.append({
            **comp,
            "descriptors": descriptors,
            "fingerprint": fp,
            "vapeability": vape,
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(compounds)} compounds")

    return enriched


# --- Main ---
if __name__ == "__main__":
    print("VapeSpectra Data Collection")
    print("=" * 40)

    # Load starter compounds
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "starter_compounds.csv")
    if os.path.exists(csv_path):
        compounds = load_compound_csv(csv_path)
        print(f"Loaded {len(compounds)} compounds from starter_compounds.csv")

        enriched = enrich_compounds(compounds)
        print(f"\nEnriched {len(enriched)} compounds with descriptors")

        # Summary
        print(f"\nVapeability summary:")
        vapeable_count = sum(1 for c in enriched if c["vapeability"]["vapeable"])
        print(f"  Vapeable: {vapeable_count}/{len(enriched)}")
        print(f"  Not vapeable: {len(enriched) - vapeable_count}/{len(enriched)}")
    else:
        print(f"Starter CSV not found at {csv_path}")
        print("Run from project root: python src/data_collection.py")
