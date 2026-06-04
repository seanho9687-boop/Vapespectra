"""
Study Module 1: SMILES and Molecular Representation
====================================================
Learn how molecules are represented as text (SMILES) and as graph objects in RDKit.

Run: python study/01_smiles_and_molecules.py
"""

from rdkit import Chem
from rdkit.Chem import Draw

print("=" * 60)
print("MODULE 1: SMILES and Molecular Representation")
print("=" * 60)

# --- 1.1 Parsing SMILES into molecule objects ---
print("\n--- 1.1 Parsing SMILES ---")

compounds = {
    "water": "O",
    "ethanol": "CCO",
    "benzene": "c1ccccc1",
    "nicotine": "CN1CCC[C@@H]1c1cccnc1",
    "etomidate": "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "THC": "CCCCCc1cc(O)c2[C@@H]3CC(=CC2c1O)[C@@](C)(C3)C",
}

for name, smiles in compounds.items():
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"  {name}: INVALID SMILES!")
    else:
        print(f"  {name:15s}  atoms={mol.GetNumAtoms():3d}  bonds={mol.GetNumBonds():3d}  SMILES={smiles}")


# --- 1.2 Understanding the molecular graph ---
print("\n--- 1.2 Molecular graph of ethanol ---")

mol = Chem.MolFromSmiles("CCO")
# Add hydrogens to see the full structure
mol_h = Chem.AddHs(mol)

print(f"  Heavy atoms (C, N, O, etc.): {mol.GetNumAtoms()}")
print(f"  Total atoms (with H):        {mol_h.GetNumAtoms()}")
print(f"  Bonds: {mol.GetNumBonds()}")

print("\n  Atom details:")
for atom in mol_h.GetAtoms():
    print(f"    Atom {atom.GetIdx()}: {atom.GetSymbol()}, "
          f"degree={atom.GetDegree()}, "
          f"aromatic={atom.GetIsAromatic()}")

print("\n  Bond details:")
for bond in mol_h.GetBonds():
    print(f"    Bond {bond.GetIdx()}: "
          f"atom {bond.GetBeginAtomIdx()} -- atom {bond.GetEndAtomIdx()}, "
          f"type={bond.GetBondTypeAsDouble()}")


# --- 1.3 Canonical SMILES ---
print("\n--- 1.3 Canonical SMILES ---")
print("  Different SMILES can represent the same molecule:")
smiles_variants = ["CCO", "OCC", "C(O)C", "C(C)O"]
for smi in smiles_variants:
    mol = Chem.MolFromSmiles(smi)
    canonical = Chem.MolToSmiles(mol)
    print(f"    Input: {smi:10s}  Canonical: {canonical}")
print("  All produce the same canonical SMILES -- RDKit normalises them.")


# --- 1.4 Invalid SMILES handling ---
print("\n--- 1.4 Handling invalid SMILES ---")
bad_smiles = "this_is_not_a_molecule"
mol = Chem.MolFromSmiles(bad_smiles)
print(f"  MolFromSmiles('{bad_smiles}') returns: {mol}")
print("  Always check: if mol is None, the SMILES was invalid.")


# --- 1.5 Drawing molecules ---
print("\n--- 1.5 Drawing molecules ---")
mols = []
names = []
for name, smiles in list(compounds.items())[2:]:  # skip water and ethanol
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mol.SetProp("_Name", name)
        mols.append(mol)
        names.append(name)

img = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(300, 300), legends=names)
img.save("study/01_molecules.png")
print("  Saved molecule grid image to study/01_molecules.png")


# --- Exercise ---
print("\n" + "=" * 60)
print("EXERCISE: Try adding these compounds and check their atom/bond counts:")
print("  1. Aspirin:    CC(=O)Oc1ccccc1C(=O)O")
print("  2. Melatonin:  CC(=O)NCCc1c[nH]c2ccc(OC)cc12")
print("  3. JWH-018:    CCCCCn1cc(C(=O)c2cccc3ccccc23)c2ccccc21")
print("  4. Fentanyl:   O=C(CC1CCN(CCc2ccccc2)CC1)N(c1ccccc1)C")
print("=" * 60)
