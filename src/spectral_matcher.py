"""
VapeSpectra - Spectral Matching Module
=======================================
Matches unknown MS/MS spectra against a predicted spectral library
using cosine similarity.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class Spectrum:
    """Represents an MS/MS spectrum."""
    mz: np.ndarray
    intensities: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Sort by m/z and normalise intensities."""
        if len(self.mz) > 0:
            order = np.argsort(self.mz)
            self.mz = self.mz[order]
            self.intensities = self.intensities[order]
            # Normalise to max = 1000
            max_int = self.intensities.max()
            if max_int > 0:
                self.intensities = self.intensities / max_int * 1000


def cosine_similarity(query: Spectrum, reference: Spectrum,
                       tolerance: float = 0.5) -> tuple[float, int]:
    """Compute cosine similarity between two spectra.

    Peaks are aligned by m/z within the specified tolerance.

    Args:
        query: the unknown spectrum
        reference: a library spectrum to compare against
        tolerance: m/z tolerance for peak alignment (Da)

    Returns:
        (cosine_score, n_matched_peaks)
    """
    if len(query.mz) == 0 or len(reference.mz) == 0:
        return 0.0, 0

    # Greedy peak matching: for each query peak, find best reference peak
    used_ref = set()
    matched_q = []
    matched_r = []

    for i, q_mz in enumerate(query.mz):
        best_j = -1
        best_diff = tolerance + 1

        for j, r_mz in enumerate(reference.mz):
            if j in used_ref:
                continue
            diff = abs(q_mz - r_mz)
            if diff <= tolerance and diff < best_diff:
                best_j = j
                best_diff = diff

        if best_j >= 0:
            used_ref.add(best_j)
            matched_q.append(query.intensities[i])
            matched_r.append(reference.intensities[best_j])

    if len(matched_q) == 0:
        return 0.0, 0

    a = np.array(matched_q, dtype=float)
    b = np.array(matched_r, dtype=float)

    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)

    if norm == 0:
        return 0.0, len(matched_q)

    return float(dot / norm), len(matched_q)


class SpectralLibrary:
    """A searchable library of predicted MS/MS spectra."""

    def __init__(self):
        self.spectra: list[Spectrum] = []

    def add_spectrum(self, spectrum: Spectrum) -> None:
        """Add a spectrum to the library."""
        self.spectra.append(spectrum)

    def search(self, query: Spectrum, tolerance: float = 0.5,
               top_n: int = 10) -> list[dict]:
        """Search the library for spectra matching the query.

        Args:
            query: unknown spectrum to search for
            tolerance: m/z tolerance for peak alignment
            top_n: number of top results to return

        Returns:
            list of dicts with compound info and scores, sorted by score
        """
        results = []

        for ref in self.spectra:
            score, n_matched = cosine_similarity(query, ref, tolerance)
            results.append({
                "name": ref.metadata.get("name", "unknown"),
                "smiles": ref.metadata.get("smiles", ""),
                "score": score,
                "n_matched_peaks": n_matched,
                "n_query_peaks": len(query.mz),
                "n_ref_peaks": len(ref.mz),
                "metadata": ref.metadata,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]

    def load_mgf(self, filepath: str) -> int:
        """Load spectra from an MGF file.

        Args:
            filepath: path to MGF file

        Returns:
            number of spectra loaded
        """
        count = 0
        current_mz = []
        current_int = []
        current_meta = {}
        in_ions = False

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if line == "BEGIN IONS":
                    in_ions = True
                    current_mz = []
                    current_int = []
                    current_meta = {}

                elif line == "END IONS":
                    if current_mz:
                        spec = Spectrum(
                            mz=np.array(current_mz),
                            intensities=np.array(current_int),
                            metadata=current_meta,
                        )
                        self.spectra.append(spec)
                        count += 1
                    in_ions = False

                elif in_ions and "=" in line:
                    key, value = line.split("=", 1)
                    current_meta[key.lower()] = value

                elif in_ions and line and line[0].isdigit():
                    parts = line.split()
                    if len(parts) >= 2:
                        current_mz.append(float(parts[0]))
                        current_int.append(float(parts[1]))

        return count

    def save_mgf(self, filepath: str) -> None:
        """Save all spectra to an MGF file.

        Args:
            filepath: output MGF file path
        """
        with open(filepath, "w", encoding="utf-8") as f:
            for spec in self.spectra:
                f.write("BEGIN IONS\n")
                for key, value in spec.metadata.items():
                    f.write(f"{key.upper()}={value}\n")
                for mz, intensity in zip(spec.mz, spec.intensities):
                    f.write(f"{mz:.4f} {intensity:.1f}\n")
                f.write("END IONS\n\n")

    def __len__(self) -> int:
        return len(self.spectra)


# --- Main demo ---
if __name__ == "__main__":
    print("VapeSpectra Spectral Matcher Demo")
    print("=" * 40)

    # Build a mini library
    library = SpectralLibrary()

    library.add_spectrum(Spectrum(
        mz=np.array([86.0, 113.1, 141.3, 245.1]),
        intensities=np.array([228, 352, 785, 1000]),
        metadata={"name": "etomidate", "smiles": "CCOC(=O)c1cncn1[C@@H](C)c1ccccc1"},
    ))
    library.add_spectrum(Spectrum(
        mz=np.array([84.1, 106.1, 117.1, 130.1, 163.1]),
        intensities=np.array([120, 250, 450, 1000, 300]),
        metadata={"name": "nicotine", "smiles": "CN1CCC[C@@H]1c1cccnc1"},
    ))
    library.add_spectrum(Spectrum(
        mz=np.array([69.0, 109.1, 137.1, 138.1, 195.1]),
        intensities=np.array([350, 500, 800, 200, 1000]),
        metadata={"name": "caffeine", "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"},
    ))

    print(f"Library contains {len(library)} spectra")

    # Search with an unknown
    unknown = Spectrum(
        mz=np.array([86.1, 113.1, 141.1, 245.1]),
        intensities=np.array([320, 450, 999, 180]),
    )

    print(f"\nSearching for unknown (4 peaks, base peak m/z 141.1)...")
    results = library.search(unknown, tolerance=0.5, top_n=5)

    print(f"\n{'Rank':>4s}  {'Compound':20s} {'Score':>8s} {'Matched':>8s}")
    print("-" * 45)
    for i, r in enumerate(results, 1):
        print(f"{i:4d}  {r['name']:20s} {r['score']:8.1%} {r['n_matched_peaks']:>8d}")
