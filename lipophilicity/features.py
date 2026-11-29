"""Convert SMILES strings into numeric molecular descriptors."""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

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


def smiles_to_fingerprint_features(smiles_list, use_maccs=True, use_ecfp=True):
    """Build MACCS keys and/or ECFP4 (radius 2, 1024 bits) fingerprints."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            parts = []
            if use_maccs:
                parts.append(np.full(167, np.nan))
            if use_ecfp:
                parts.append(np.full(1024, np.nan))
            rows.append(np.concatenate(parts))
            continue
        parts = []
        if use_maccs:
            parts.append(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=float))
        if use_ecfp:
            parts.append(np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=float))
        rows.append(np.concatenate(parts))

    names = []
    if use_maccs:
        names.extend(f"MACCS_{i}" for i in range(167))
    if use_ecfp:
        names.extend(f"ECFP4_{i}" for i in range(1024))
    return np.asarray(rows, dtype=float), names


def smiles_to_conjoint_features(smiles_list):
    """Descriptors plus the conjoint MACCS+ECFP fingerprint from Xie et al. (2020)."""
    descriptors, descriptor_names = smiles_to_features(smiles_list)
    fingerprints, fingerprint_names = smiles_to_fingerprint_features(smiles_list)
    combined = np.concatenate([descriptors, fingerprints], axis=1)
    return combined, descriptor_names + fingerprint_names
