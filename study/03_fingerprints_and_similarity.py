"""
Study Module 3: Molecular Fingerprints and Tanimoto Similarity
===============================================================
Learn how molecules are encoded as bit vectors and how structural
similarity is measured. This is the foundation of the similarity
search and the ML feature vector.

Run: python study/03_fingerprints_and_similarity.py
"""

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw
import numpy as np

print("=" * 60)
print("MODULE 3: Fingerprints and Tanimoto Similarity")
print("=" * 60)

# --- 3.1 What is a Morgan fingerprint? ---
print("\n--- 3.1 Generating Morgan fingerprints ---")

etomidate = Chem.MolFromSmiles("CCOC(=O)c1cncn1[C@@H](C)c1ccccc1")

# Morgan fingerprint, radius 2, 2048 bits (= ECFP4)
fp = AllChem.GetMorganFingerprintAsBitVect(etomidate, radius=2, nBits=2048)

# Convert to numpy array to inspect
arr = np.zeros(2048)
DataStructs.ConvertToNumpyArray(fp, arr)

print(f"  Fingerprint length: {len(fp)} bits")
print(f"  Bits set to 1:     {int(arr.sum())} out of 2048")
print(f"  First 50 bits:     {''.join(str(int(b)) for b in arr[:50])}")
print(f"  Each '1' means: 'this molecule contains a specific substructure'")


# --- 3.2 Comparing two molecules ---
print("\n--- 3.2 Tanimoto similarity ---")
print("  Tanimoto = (shared ON bits) / (total ON bits in either molecule)")
print("  Range: 0.0 (completely different) to 1.0 (identical)")

compounds = {
    "etomidate": "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1",
    "deschloroetomidate": "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1",  # very similar
    "nicotine": "CN1CCC[C@@H]1c1cccnc1",
    "JWH-018": "CCCCCn1cc(C(=O)c2cccc3ccccc23)c2ccccc21",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "vanillin": "O=Cc1ccc(O)c(OC)c1",
}

# Compute all fingerprints
fps = {}
for name, smiles in compounds.items():
    mol = Chem.MolFromSmiles(smiles)
    fps[name] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)

# Compare etomidate against everything
print(f"\n  Similarity to etomidate:")
print(f"  {'Compound':25s} {'Tanimoto':>10s}  Interpretation")
print("  " + "-" * 60)
for name, fp in fps.items():
    sim = DataStructs.TanimotoSimilarity(fps["etomidate"], fp)
    if sim > 0.7:
        interp = "STRONG match"
    elif sim > 0.4:
        interp = "Moderate similarity"
    elif sim > 0.2:
        interp = "Weak similarity"
    else:
        interp = "No meaningful similarity"
    print(f"  {name:25s} {sim:10.3f}  {interp}")


# --- 3.3 Full similarity matrix ---
print("\n--- 3.3 Pairwise similarity matrix ---")
names = list(fps.keys())
print(f"\n  {'':20s}", end="")
for n in names:
    print(f"{n[:8]:>9s}", end="")
print()

for i, n1 in enumerate(names):
    print(f"  {n1:20s}", end="")
    for j, n2 in enumerate(names):
        sim = DataStructs.TanimotoSimilarity(fps[n1], fps[n2])
        print(f"{sim:9.2f}", end="")
    print()

print("\n  This matrix becomes a heatmap in your visualisation.")


# --- 3.4 Using fingerprints as ML features ---
print("\n--- 3.4 Fingerprint as feature vector for scikit-learn ---")

# Convert fingerprint to numpy array (for RF input)
X = []
y = []
compound_names = []
labels = {"etomidate": 1, "nicotine": 1, "JWH-018": 1,
          "caffeine": 0, "glucose": 0, "vanillin": 0}

for name, smiles in compounds.items():
    if name in labels:
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        arr = np.zeros(2048)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X.append(arr)
        y.append(labels[name])
        compound_names.append(name)

X = np.array(X)
y = np.array(y)

print(f"  Feature matrix shape: {X.shape}  (6 compounds x 2048 fingerprint bits)")
print(f"  Labels: {y}  (1=psychoactive, 0=not)")
print(f"  This is what you feed into RandomForestClassifier.fit(X, y)")
print(f"  Same concept as NarcoticQ's 16-element feature vector, just bigger.")


# --- 3.5 Similarity search: find nearest known drug ---
print("\n--- 3.5 Similarity search: unknown compound ---")

# Simulate an unknown: a chloro-etomidate analogue
unknown_smiles = "CCOC(=O)c1cncn1[C@@H](C)c1ccc(Cl)cc1"
unknown_mol = Chem.MolFromSmiles(unknown_smiles)
unknown_fp = AllChem.GetMorganFingerprintAsBitVect(unknown_mol, 2, 2048)

print(f"  Unknown: {unknown_smiles}")
print(f"  (This is a chloro-substituted etomidate analogue)\n")

results = []
for name, fp in fps.items():
    sim = DataStructs.TanimotoSimilarity(unknown_fp, fp)
    results.append((name, sim))

results.sort(key=lambda x: x[1], reverse=True)
print(f"  {'Rank':>4s}  {'Compound':25s} {'Tanimoto':>10s}")
print("  " + "-" * 45)
for i, (name, sim) in enumerate(results, 1):
    marker = " <-- closest match" if i == 1 else ""
    print(f"  {i:4d}  {name:25s} {sim:10.3f}{marker}")

print("\n  The tool correctly identifies etomidate as the closest known compound.")
print("  In VapeSpectra, this becomes: 'unknown is structurally similar to etomidate'")


# --- Exercise ---
print("\n" + "=" * 60)
print("EXERCISE:")
print("  1. Add fentanyl and methamphetamine to the compound list")
print("  2. Create an unknown that's a fentanyl analogue (change one group)")
print("  3. Does the similarity search correctly identify it?")
print("  4. Try changing nBits from 2048 to 1024 and 512 -- does accuracy change?")
print("=" * 60)
