"""
Study Module 2: Molecular Descriptors
======================================
Learn how RDKit computes numbers (descriptors) from molecular structure.
These numbers become feature vectors for machine learning.

Run: python study/02_molecular_descriptors.py
"""

from rdkit import Chem
from rdkit.Chem import Descriptors
import csv

print("=" * 60)
print("MODULE 2: Molecular Descriptors")
print("=" * 60)

# --- 2.1 Key descriptors explained ---
print("\n--- 2.1 Computing descriptors for etomidate ---")

mol = Chem.MolFromSmiles("CCOC(=O)c1cncn1[C@@H](C)c1ccccc1")

descriptors = {
    "Molecular Weight": Descriptors.MolWt(mol),
    "logP (lipophilicity)": Descriptors.MolLogP(mol),
    "TPSA (polar surface area)": Descriptors.TPSA(mol),
    "H-bond donors": Descriptors.NumHDonors(mol),
    "H-bond acceptors": Descriptors.NumHAcceptors(mol),
    "Aromatic rings": Descriptors.NumAromaticRings(mol),
    "Rotatable bonds": Descriptors.NumRotatableBonds(mol),
    "Fraction CSP3 (3D-ness)": Descriptors.FractionCSP3(mol),
    "Heavy atom count": Descriptors.HeavyAtomCount(mol),
}

for name, value in descriptors.items():
    print(f"  {name:30s} = {value}")


# --- 2.2 Why logP matters for vapes ---
print("\n--- 2.2 logP comparison (vape relevance) ---")
print("  logP = lipophilicity. Higher = more fat-soluble.")
print("  Vapeable range: logP 1-5 (dissolves in e-liquid AND absorbs in lungs)")

compounds = {
    "Etomidate (drug)": "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1",
    "THC (drug)": "CCCCCc1cc(O)c2[C@@H]3CC(=CC2c1O)[C@@](C)(C3)C",
    "Nicotine (additive)": "CN1CCC[C@@H]1c1cccnc1",
    "Caffeine (low risk)": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Glucose (not vapeable)": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "Propylene glycol (base)": "CC(O)CO",
}

print(f"\n  {'Compound':30s} {'logP':>8s} {'TPSA':>8s} {'MW':>8s}  Vapeable?")
print("  " + "-" * 75)
for name, smiles in compounds.items():
    mol = Chem.MolFromSmiles(smiles)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    mw = Descriptors.MolWt(mol)

    vapeable = "YES" if (1 <= logp <= 5 and tpsa < 90 and mw < 500) else "NO"
    print(f"  {name:30s} {logp:8.2f} {tpsa:8.2f} {mw:8.2f}  {vapeable}")

print("\n  Notice: glucose has negative logP (hydrophilic) and high TPSA")
print("  -- it can't dissolve in e-liquid or cross membranes. Not vapeable.")


# --- 2.3 All available descriptors ---
print("\n--- 2.3 How many descriptors does RDKit have? ---")
all_descs = Descriptors.descList
print(f"  Total available descriptors: {len(all_descs)}")
print("  First 10:")
for name, func in all_descs[:10]:
    print(f"    {name}")
print("  ... and many more. We only use ~10-15 key ones for VapeSpectra.")


# --- 2.4 Building a descriptor table for multiple compounds ---
print("\n--- 2.4 Descriptor table (this becomes your ML feature matrix) ---")

compound_data = [
    ("etomidate", "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1", "yes"),
    ("nicotine", "CN1CCC[C@@H]1c1cccnc1", "yes"),
    ("JWH-018", "CCCCCn1cc(C(=O)c2cccc3ccccc23)c2ccccc21", "yes"),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "no"),
    ("vanillin", "O=Cc1ccc(O)c(OC)c1", "no"),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "no"),
]

print(f"\n  {'Name':15s} {'MW':>7s} {'logP':>7s} {'TPSA':>7s} {'Rings':>6s} {'RotB':>6s} {'Psycho':>7s}")
print("  " + "-" * 60)

for name, smiles, psychoactive in compound_data:
    mol = Chem.MolFromSmiles(smiles)
    print(f"  {name:15s} "
          f"{Descriptors.MolWt(mol):7.1f} "
          f"{Descriptors.MolLogP(mol):7.2f} "
          f"{Descriptors.TPSA(mol):7.2f} "
          f"{Descriptors.NumAromaticRings(mol):6d} "
          f"{Descriptors.NumRotatableBonds(mol):6d} "
          f"{psychoactive:>7s}")

print("\n  This table IS your training data for the psychoactivity classifier.")
print("  Each row = one compound. Each column = one feature. Last column = label.")


# --- Exercise ---
print("\n" + "=" * 60)
print("EXERCISE:")
print("  1. Add 5 more compounds from data/starter_compounds.csv")
print("  2. Compute their descriptors")
print("  3. Which descriptor best separates drugs from non-drugs?")
print("     (Hint: compare logP and TPSA distributions)")
print("=" * 60)
