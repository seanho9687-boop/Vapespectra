"""
VapeSpectra - Risk Scoring Module
==================================
Scores candidate compounds by psychoactivity probability, structural
similarity to known drugs, and physicochemical properties.
"""

import numpy as np
from dataclasses import dataclass
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestClassifier
import pickle
import os


@dataclass
class RiskReport:
    """Risk assessment for a candidate compound."""
    compound_name: str
    smiles: str
    spectral_score: float
    psychoactivity_prob: float
    nearest_scheduled_drug: str
    nearest_scheduled_tanimoto: float
    drug_class_prediction: str
    mw: float
    logp: float
    tpsa: float
    vapeable: bool
    risk_level: str  # HIGH, MODERATE, LOW
    combined_score: float


def compute_features(smiles: str) -> np.ndarray | None:
    """Compute feature vector (fingerprint + descriptors) for a compound.

    Args:
        smiles: canonical SMILES

    Returns:
        numpy array of shape (2055,) or None if invalid
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Morgan fingerprint (2048 bits)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
    fp_arr = np.zeros(2048)
    DataStructs.ConvertToNumpyArray(fp, fp_arr)

    # Key descriptors (7 values)
    descriptors = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
    ])

    return np.concatenate([fp_arr, descriptors])


class RiskScorer:
    """Scores candidate compounds for psychoactivity and risk."""

    def __init__(self):
        self.rf_model: RandomForestClassifier | None = None
        self.scheduled_drugs: list[dict] = []  # [{name, smiles, fp, class}]

    def train(self, compounds: list[dict]) -> dict:
        """Train the psychoactivity classifier.

        Args:
            compounds: list of dicts with 'smiles' and 'psychoactive' (bool) keys

        Returns:
            dict with training metrics
        """
        X = []
        y = []
        for comp in compounds:
            features = compute_features(comp["smiles"])
            if features is not None:
                X.append(features)
                y.append(1 if comp.get("psychoactive") in (True, "yes") else 0)

        X = np.array(X)
        y = np.array(y)

        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",  # handle class imbalance
            random_state=42,
        )
        self.rf_model.fit(X, y)

        # Store scheduled drugs for similarity comparison
        self.scheduled_drugs = []
        for comp in compounds:
            if comp.get("scheduled_sg") in (True, "yes", "yes_first", "yes_second"):
                mol = Chem.MolFromSmiles(comp["smiles"])
                if mol:
                    self.scheduled_drugs.append({
                        "name": comp.get("compound_name", "unknown"),
                        "smiles": comp["smiles"],
                        "fp": AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048),
                        "drug_class": comp.get("drug_class", "unknown"),
                    })

        return {
            "n_compounds": len(X),
            "n_positive": int(y.sum()),
            "n_negative": int(len(y) - y.sum()),
            "n_scheduled": len(self.scheduled_drugs),
        }

    def score_compound(self, smiles: str, spectral_score: float = 0.0,
                        compound_name: str = "unknown") -> RiskReport | None:
        """Score a single compound for risk.

        Args:
            smiles: SMILES string of the candidate
            spectral_score: cosine similarity score from spectral matching
            compound_name: name for the report

        Returns:
            RiskReport or None if SMILES is invalid
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Compute features
        features = compute_features(smiles)
        if features is None:
            return None

        # Psychoactivity prediction
        psycho_prob = 0.5  # default if model not trained
        if self.rf_model is not None:
            psycho_prob = float(self.rf_model.predict_proba(
                features.reshape(1, -1)
            )[0][1])

        # Nearest scheduled drug
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        nearest_name = "none"
        nearest_sim = 0.0
        nearest_class = "unknown"

        for sched in self.scheduled_drugs:
            sim = DataStructs.TanimotoSimilarity(fp, sched["fp"])
            if sim > nearest_sim:
                nearest_sim = sim
                nearest_name = sched["name"]
                nearest_class = sched["drug_class"]

        # Physicochemical properties
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        vapeable = (1 <= logp <= 5) and (tpsa < 90) and (mw < 500)

        # Combined risk score
        combined = (
            0.5 * spectral_score +
            0.3 * psycho_prob +
            0.2 * nearest_sim
        )

        # Risk level
        if psycho_prob > 0.7 and vapeable:
            risk_level = "HIGH"
        elif psycho_prob > 0.4 or nearest_sim > 0.6:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        return RiskReport(
            compound_name=compound_name,
            smiles=smiles,
            spectral_score=spectral_score,
            psychoactivity_prob=psycho_prob,
            nearest_scheduled_drug=nearest_name,
            nearest_scheduled_tanimoto=nearest_sim,
            drug_class_prediction=nearest_class,
            mw=mw,
            logp=logp,
            tpsa=tpsa,
            vapeable=vapeable,
            risk_level=risk_level,
            combined_score=combined,
        )

    def save_model(self, filepath: str) -> None:
        """Save trained model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump({
                "rf_model": self.rf_model,
                "scheduled_drugs_meta": [
                    {"name": d["name"], "smiles": d["smiles"],
                     "drug_class": d["drug_class"]}
                    for d in self.scheduled_drugs
                ],
            }, f)

    def load_model(self, filepath: str) -> None:
        """Load trained model from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.rf_model = data["rf_model"]
            # Rebuild fingerprints from saved SMILES
            self.scheduled_drugs = []
            for meta in data.get("scheduled_drugs_meta", []):
                mol = Chem.MolFromSmiles(meta["smiles"])
                if mol:
                    self.scheduled_drugs.append({
                        **meta,
                        "fp": AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048),
                    })


def format_risk_report(report: RiskReport) -> str:
    """Format a RiskReport as a readable text block."""
    lines = [
        "=" * 50,
        "  VAPESPECTRA RISK ASSESSMENT",
        "=" * 50,
        f"  Compound:     {report.compound_name}",
        f"  SMILES:       {report.smiles}",
        f"",
        f"  SPECTRAL MATCH:   {report.spectral_score:.0%}",
        f"  PSYCHOACTIVITY:   {report.psychoactivity_prob:.0%} likely",
        f"  VAPEABILITY:      {'YES' if report.vapeable else 'NO'}",
        f"  RISK LEVEL:       {report.risk_level}",
        f"  COMBINED SCORE:   {report.combined_score:.3f}",
        f"",
        f"  Properties:",
        f"    MW:   {report.mw:.2f}",
        f"    logP: {report.logp:.2f}",
        f"    TPSA: {report.tpsa:.2f}",
        f"",
        f"  Nearest scheduled drug:",
        f"    {report.nearest_scheduled_drug} "
        f"(Tanimoto={report.nearest_scheduled_tanimoto:.3f}, "
        f"class={report.drug_class_prediction})",
        "=" * 50,
    ]
    return "\n".join(lines)


# --- Main demo ---
if __name__ == "__main__":
    from data_collection import load_compound_csv

    print("VapeSpectra Risk Scorer Demo")
    print("=" * 40)

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "starter_compounds.csv")
    compounds = load_compound_csv(csv_path)
    print(f"Loaded {len(compounds)} compounds")

    scorer = RiskScorer()
    stats = scorer.train(compounds)
    print(f"Trained: {stats}")

    # Score an unknown
    unknown_smiles = "CCOC(=O)c1cncn1[C@@H](C)c1ccc(Cl)cc1"
    report = scorer.score_compound(unknown_smiles, spectral_score=0.82,
                                    compound_name="chloro-etomidate")
    if report:
        print(f"\n{format_risk_report(report)}")
