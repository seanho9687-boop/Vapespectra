"""
Study Module 7: Mini Project — Putting It All Together
=======================================================
A tiny end-to-end pipeline: compound database + fingerprints +
similarity search + risk scoring. This is VapeSpectra in miniature.

Run: python study/07_mini_project.py
"""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Draw

print("=" * 60)
print("MODULE 7: Mini Project — VapeSpectra in Miniature")
print("=" * 60)

# =====================================================
# STEP 1: Build a mini compound database
# =====================================================
print("\n--- STEP 1: Compound Database ---")

DATABASE = [
    # (name, smiles, psychoactive, drug_class, scheduled_sg)
    ("etomidate", "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1", True, "anaesthetic", False),
    ("nicotine", "CN1CCC[C@@H]1c1cccnc1", True, "stimulant", False),
    ("THC", "CCCCCc1cc(O)c2[C@@H]3CC(=CC2c1O)[C@@](C)(C3)C", True, "cannabinoid", True),
    ("JWH-018", "CCCCCn1cc(C(=O)c2cccc3ccccc23)c2ccccc21", True, "synth_cannabinoid", True),
    ("methamphetamine", "CC(NC)Cc1ccccc1", True, "stimulant", True),
    ("fentanyl", "O=C(CC1CCN(CCc2ccccc2)CC1)N(c1ccccc1)C", True, "opioid", True),
    ("ketamine", "O=C(c1ccccc1Cl)C1(NC)CCCCC1", True, "dissociative", True),
    ("melatonin", "CC(=O)NCCc1c[nH]c2ccc(OC)cc12", True, "hormone", False),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", False, "stimulant", False),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C", False, "anaesthetic", False),
    ("phenacetin", "CCOc1ccc(NC(C)=O)cc1", False, "analgesic", False),
    ("propylene_glycol", "CC(O)CO", False, "base", False),
    ("vanillin", "O=Cc1ccc(O)c(OC)c1", False, "flavouring", False),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", False, "sugar", False),
    ("vitamin_e_acetate", "CC(=O)Oc1c(C)c(C)c2CCC(C)(CCCC(C)CCCC(C)CCCC(C)C)Oc2c1C", False, "cutting_agent", False),
]

print(f"  Loaded {len(DATABASE)} compounds")
print(f"  Psychoactive: {sum(1 for d in DATABASE if d[2])}")
print(f"  Non-psychoactive: {sum(1 for d in DATABASE if not d[2])}")
print(f"  Scheduled in SG: {sum(1 for d in DATABASE if d[4])}")


# =====================================================
# STEP 2: Compute fingerprints and descriptors
# =====================================================
print("\n--- STEP 2: Compute Fingerprints & Descriptors ---")

compound_data = []
for name, smiles, psychoactive, drug_class, scheduled in DATABASE:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"  WARNING: Could not parse {name}")
        continue

    # Morgan fingerprint
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)

    # Key descriptors
    desc = {
        "mw": Descriptors.MolWt(mol),
        "logp": Descriptors.MolLogP(mol),
        "tpsa": Descriptors.TPSA(mol),
        "aromatic_rings": Descriptors.NumAromaticRings(mol),
        "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
        "hbd": Descriptors.NumHDonors(mol),
        "hba": Descriptors.NumHAcceptors(mol),
    }

    compound_data.append({
        "name": name,
        "smiles": smiles,
        "mol": mol,
        "fp": fp,
        "descriptors": desc,
        "psychoactive": psychoactive,
        "drug_class": drug_class,
        "scheduled_sg": scheduled,
    })

print(f"  Computed fingerprints and descriptors for {len(compound_data)} compounds")

# Display descriptor table
print(f"\n  {'Name':20s} {'MW':>7s} {'logP':>7s} {'TPSA':>7s} {'Rings':>6s} {'Psycho':>7s} {'Sched':>6s}")
print("  " + "-" * 65)
for c in compound_data:
    d = c["descriptors"]
    print(f"  {c['name']:20s} {d['mw']:7.1f} {d['logp']:7.2f} {d['tpsa']:7.2f} "
          f"{d['aromatic_rings']:6d} {'yes' if c['psychoactive'] else 'no':>7s} "
          f"{'yes' if c['scheduled_sg'] else 'no':>6s}")


# =====================================================
# STEP 3: Psychoactivity classifier
# =====================================================
print("\n\n--- STEP 3: Train Psychoactivity Classifier ---")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, LeaveOneOut
from sklearn.metrics import classification_report

# Build feature matrix: fingerprint + descriptors
X = []
y = []
names = []
for c in compound_data:
    fp_arr = np.zeros(2048)
    DataStructs.ConvertToNumpyArray(c["fp"], fp_arr)
    desc_arr = list(c["descriptors"].values())
    features = np.concatenate([fp_arr, desc_arr])
    X.append(features)
    y.append(1 if c["psychoactive"] else 0)
    names.append(c["name"])

X = np.array(X)
y = np.array(y)

print(f"  Feature matrix: {X.shape} (compounds x features)")
print(f"  Labels: {y}")

# Leave-one-out CV (small dataset)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
loo = LeaveOneOut()
y_pred = cross_val_predict(rf, X, y, cv=loo)

print(f"\n  Leave-one-out results:")
for i, (name, true, pred) in enumerate(zip(names, y, y_pred)):
    status = "OK" if true == pred else "WRONG"
    print(f"    {name:20s}  true={true}  pred={pred}  {status}")

print(f"\n{classification_report(y, y_pred, target_names=['not_drug', 'drug'])}")


# =====================================================
# STEP 4: Similarity search for unknown compound
# =====================================================
print("\n--- STEP 4: Identify Unknown Compound ---")

# Simulate an unknown: chloro-etomidate analogue
unknown_smiles = "CCOC(=O)c1cncn1[C@@H](C)c1ccc(Cl)cc1"
unknown_mol = Chem.MolFromSmiles(unknown_smiles)
unknown_fp = AllChem.GetMorganFingerprintAsBitVect(unknown_mol, 2, 2048)

print(f"  Unknown SMILES: {unknown_smiles}")
print(f"  (A chloro-substituted etomidate analogue)\n")

# Structural similarity to all known compounds
sim_results = []
for c in compound_data:
    tanimoto = DataStructs.TanimotoSimilarity(unknown_fp, c["fp"])
    sim_results.append((c["name"], tanimoto, c["psychoactive"],
                        c["drug_class"], c["scheduled_sg"]))

sim_results.sort(key=lambda x: x[1], reverse=True)

print(f"  {'Rank':>4s}  {'Compound':20s} {'Tanimoto':>9s} {'Psycho':>7s} {'Class':>18s} {'Sched':>6s}")
print("  " + "-" * 70)
for i, (name, sim, psycho, cls, sched) in enumerate(sim_results[:5], 1):
    print(f"  {i:4d}  {name:20s} {sim:9.3f} {'yes' if psycho else 'no':>7s} {cls:>18s} {'yes' if sched else 'no':>6s}")

# Predict psychoactivity of unknown
rf.fit(X, y)  # train on full dataset
unknown_fp_arr = np.zeros(2048)
DataStructs.ConvertToNumpyArray(unknown_fp, unknown_fp_arr)
unknown_desc = [
    Descriptors.MolWt(unknown_mol),
    Descriptors.MolLogP(unknown_mol),
    Descriptors.TPSA(unknown_mol),
    Descriptors.NumAromaticRings(unknown_mol),
    Descriptors.NumRotatableBonds(unknown_mol),
    Descriptors.NumHDonors(unknown_mol),
    Descriptors.NumHAcceptors(unknown_mol),
]
unknown_features = np.concatenate([unknown_fp_arr, unknown_desc]).reshape(1, -1)
psycho_prob = rf.predict_proba(unknown_features)[0][1]

# Vapeability check
logp = Descriptors.MolLogP(unknown_mol)
tpsa = Descriptors.TPSA(unknown_mol)
mw = Descriptors.MolWt(unknown_mol)
vapeable = logp >= 1 and logp <= 5 and tpsa < 90 and mw < 500


# =====================================================
# STEP 5: Generate report
# =====================================================
print("\n\n--- STEP 5: VapeSpectra Report ---")
print("=" * 60)
print("  VAPESPECTRA ANALYSIS REPORT")
print("=" * 60)
print(f"  Query: {unknown_smiles}")
print(f"  MW: {mw:.2f}  logP: {logp:.2f}  TPSA: {tpsa:.2f}")
print(f"")
print(f"  PSYCHOACTIVITY:  {psycho_prob:.0%} likely psychoactive")
print(f"  VAPEABILITY:     {'YES' if vapeable else 'NO'} (BP<350, logP 1-5, MW<500)")
print(f"  RISK LEVEL:      {'HIGH' if psycho_prob > 0.7 and vapeable else 'MODERATE' if psycho_prob > 0.4 else 'LOW'}")
print(f"")
print(f"  TOP STRUCTURAL MATCHES:")
for i, (name, sim, psycho, cls, sched) in enumerate(sim_results[:3], 1):
    sched_text = "SCHEDULED (First Schedule)" if sched else "Not scheduled"
    print(f"    {i}. {name} (Tanimoto={sim:.3f}, class={cls}, {sched_text})")
print(f"")
print(f"  RECOMMENDATION:")
if psycho_prob > 0.7:
    nearest = sim_results[0]
    print(f"    HIGH RISK compound. Structurally similar to {nearest[0]}.")
    if nearest[4]:
        print(f"    {nearest[0]} is a First Schedule substance under the MDA.")
        print(f"    This compound may qualify as a structural analogue.")
    print(f"    Recommend: priority confirmatory LC-MS/MS analysis.")
else:
    print(f"    Low risk. Likely a cutting agent or additive.")
    print(f"    Standard analysis priority.")
print("=" * 60)


# --- Summary ---
print("\n\nThis mini project demonstrates the full VapeSpectra pipeline:")
print("  1. Compound database with SMILES")
print("  2. RDKit fingerprints + descriptors")
print("  3. Random Forest psychoactivity classifier")
print("  4. Tanimoto similarity search")
print("  5. Combined risk report")
print("\nThe real VapeSpectra adds:")
print("  - CFM-ID predicted spectra + cosine spectral matching")
print("  - 300-500 compounds instead of 15")
print("  - Streamlit web interface")
print("  - PDF export")
print("  - matchms for professional spectral handling")
