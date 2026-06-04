"""
Study Module 5: Spectral Matching with Cosine Similarity
=========================================================
Learn how an unknown MS/MS spectrum is compared against a library
of predicted spectra to find candidate identifications.

Run: python study/05_spectral_matching.py

NOTE: Requires matchms. Install: pip install matchms
"""

import numpy as np

print("=" * 60)
print("MODULE 5: Spectral Matching with Cosine Similarity")
print("=" * 60)

# --- 5.1 Manual cosine similarity ---
print("\n--- 5.1 Cosine similarity by hand ---")
print("""
  Two spectra are compared by treating peak intensities as vectors
  and computing the cosine of the angle between them.

  Cosine similarity = (A . B) / (|A| x |B|)

  Where A and B are intensity vectors aligned by m/z.
""")

# Experimental spectrum (from instrument)
exp_mz = np.array([86.1, 113.1, 141.1, 245.1])
exp_int = np.array([320, 450, 999, 180])

# Predicted spectrum (from CFM-ID)
pred_mz = np.array([86.0, 113.1, 141.3, 245.1])
pred_int = np.array([228, 352, 785, 1000])

print("  Experimental (from your LC-MS/MS):")
for mz, intensity in zip(exp_mz, exp_int):
    bar = "#" * int(intensity / 30)
    print(f"    m/z {mz:7.1f}  int {intensity:6.0f}  {bar}")

print("\n  Predicted (from CFM-ID for etomidate):")
for mz, intensity in zip(pred_mz, pred_int):
    bar = "#" * int(intensity / 30)
    print(f"    m/z {mz:7.1f}  int {intensity:6.0f}  {bar}")

# Step 1: Align peaks (within tolerance)
print("\n  Step 1: Align peaks by m/z (tolerance = 0.5 Da)")
tolerance = 0.5
aligned_pairs = []
for i, mz1 in enumerate(exp_mz):
    for j, mz2 in enumerate(pred_mz):
        if abs(mz1 - mz2) <= tolerance:
            aligned_pairs.append((i, j, mz1, mz2))
            print(f"    exp m/z {mz1:.1f} <-> pred m/z {mz2:.1f}  (diff = {abs(mz1-mz2):.1f})")

# Step 2: Compute cosine
A = exp_int  # experimental intensities
B = pred_int  # predicted intensities

dot_product = np.dot(A, B)
norm_a = np.linalg.norm(A)
norm_b = np.linalg.norm(B)
cosine = dot_product / (norm_a * norm_b)

print(f"\n  Step 2: Cosine similarity")
print(f"    A . B    = {dot_product:,.0f}")
print(f"    |A|      = {norm_a:,.2f}")
print(f"    |B|      = {norm_b:,.2f}")
print(f"    Cosine   = {cosine:.4f}")
print(f"    Score    = {cosine:.1%}")


# --- 5.2 Searching against a library ---
print("\n\n--- 5.2 Searching against a mini library ---")

# Mini predicted library (simulated CFM-ID outputs)
library = {
    "etomidate": {
        "mz": np.array([86.0, 113.1, 141.3, 245.1]),
        "intensity": np.array([228, 352, 785, 1000]),
    },
    "nicotine": {
        "mz": np.array([84.1, 106.1, 117.1, 130.1, 163.1]),
        "intensity": np.array([120, 250, 450, 1000, 300]),
    },
    "caffeine": {
        "mz": np.array([69.0, 109.1, 137.1, 138.1, 195.1]),
        "intensity": np.array([350, 500, 800, 200, 1000]),
    },
    "JWH-018": {
        "mz": np.array([127.1, 155.1, 214.1, 284.1, 342.2]),
        "intensity": np.array([200, 400, 1000, 800, 600]),
    },
    "phenacetin": {
        "mz": np.array([80.1, 108.1, 110.1, 138.1, 180.1]),
        "intensity": np.array([150, 1000, 400, 250, 500]),
    },
}

# Unknown spectrum (the analyst's data)
unknown_mz = np.array([86.1, 113.1, 141.1, 245.1])
unknown_int = np.array([320, 450, 999, 180])

print(f"  Unknown spectrum: 4 peaks, base peak m/z 141.1")
print(f"  Searching against library of {len(library)} predicted spectra...\n")


def cosine_score(query_mz, query_int, ref_mz, ref_int, tolerance=0.5):
    """Simplified cosine scoring between two spectra."""
    # Find matching peaks within tolerance
    matched_q = []
    matched_r = []

    for i, qmz in enumerate(query_mz):
        best_j = -1
        best_diff = tolerance + 1
        for j, rmz in enumerate(ref_mz):
            diff = abs(qmz - rmz)
            if diff <= tolerance and diff < best_diff:
                best_j = j
                best_diff = diff
        if best_j >= 0:
            matched_q.append(query_int[i])
            matched_r.append(ref_int[best_j])

    if len(matched_q) == 0:
        return 0.0, 0

    a = np.array(matched_q, dtype=float)
    b = np.array(matched_r, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0, len(matched_q)
    return float(np.dot(a, b) / norm), len(matched_q)


results = []
for name, spec in library.items():
    score, n_matched = cosine_score(unknown_mz, unknown_int,
                                     spec["mz"], spec["intensity"])
    results.append((name, score, n_matched))

results.sort(key=lambda x: x[1], reverse=True)

print(f"  {'Rank':>4s}  {'Compound':20s} {'Score':>8s} {'Peaks matched':>15s}")
print("  " + "-" * 55)
for i, (name, score, n_matched) in enumerate(results, 1):
    marker = " <-- best match" if i == 1 else ""
    print(f"  {i:4d}  {name:20s} {score:8.1%} {n_matched:>15d}{marker}")

print("\n  Etomidate correctly ranks first -- its predicted spectrum")
print("  most closely matches the unknown's fragmentation pattern.")


# --- 5.3 Using matchms (the real library) ---
print("\n--- 5.3 Using matchms library ---")
print("""
  In VapeSpectra, you'll use the matchms Python library instead
  of the manual calculation above. It handles:
  - Peak alignment with configurable tolerance
  - Intensity normalisation
  - Multiple similarity metrics (CosineGreedy, CosineHungarian, etc.)
  - MGF file reading/writing

  Example code (run after installing matchms):

    from matchms import Spectrum, calculate_scores
    from matchms.similarity import CosineGreedy

    unknown = Spectrum(mz=np.array([86.1, 113.1, 141.1, 245.1]),
                       intensities=np.array([320, 450, 999, 180]))

    library = [Spectrum(mz=..., intensities=..., metadata={"name": "etomidate"}),
               Spectrum(mz=..., intensities=..., metadata={"name": "nicotine"}),
               ...]

    scores = calculate_scores(library, [unknown], CosineGreedy(tolerance=0.5))
""")


# --- Exercise ---
print("=" * 60)
print("EXERCISE:")
print("  1. Modify the unknown spectrum: remove one peak (e.g., m/z 86.1)")
print("     Does etomidate still rank first? What happens to the score?")
print("  2. Add noise: shift m/z values by +0.3. Does matching still work?")
print("  3. Add a new compound to the library with similar peaks to etomidate")
print("     How does the ranking change?")
print("=" * 60)
