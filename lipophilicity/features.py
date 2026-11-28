"""Convert SMILES strings into numeric molecular descriptors."""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DESCRIPTORS = [
    ("MolWt", Descriptors.MolWt),
    ("HeavyAtomMolWt", Descriptors.HeavyAtomMolWt),
    ("ExactMolWt", Descriptors.ExactMolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("MolMR", Descriptors.MolMR),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
    ("NumAliphaticRings", Descriptors.NumAliphaticRings),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NumHeteroatoms", Descriptors.NumHeteroatoms),
    ("BalabanJ", Descriptors.BalabanJ),
    ("BertzCT", Descriptors.BertzCT),
    ("Chi0v", Descriptors.Chi0v),
    ("Kappa1", Descriptors.Kappa1),
    ("Kappa2", Descriptors.Kappa2),
    ("Phi", Descriptors.Phi),
    ("LabuteASA", Descriptors.LabuteASA),
    ("NumSaturatedRings", rdMolDescriptors.CalcNumSaturatedRings),
    ("NumAmideBonds", rdMolDescriptors.CalcNumAmideBonds),
    ("NumBridgeheadAtoms", rdMolDescriptors.CalcNumBridgeheadAtoms),
    ("NumSpiroAtoms", rdMolDescriptors.CalcNumSpiroAtoms),
]


def smiles_to_features(smiles_list):
    """Return a feature matrix and the list of descriptor names."""
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        values = []
        for _, func in DESCRIPTORS:
            try:
                value = func(mol) if mol is not None else np.nan
            except Exception:
                value = np.nan
            values.append(float(value))
        rows.append(values)

    features = np.asarray(rows, dtype=float)
    features[~np.isfinite(features)] = np.nan
    return features, [name for name, _ in DESCRIPTORS]
