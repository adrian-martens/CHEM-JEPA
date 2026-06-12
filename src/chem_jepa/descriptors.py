"""Optional cheminformatic descriptor helpers.

The core model package does not require RDKit or DRFP at import time. Install the
``chem`` extra to use these helpers:

``pip install -e ".[chem]"``
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _require_rdkit():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem, Descriptors, MACCSkeys
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "RDKit is required for molecular descriptors. Install `chem-jepa[chem]`."
        ) from exc
    return Chem, DataStructs, AllChem, Descriptors, MACCSkeys


def _bitvect_to_numpy(bitvect, *, n_bits: int | None = None) -> np.ndarray:
    _, DataStructs, _, _, _ = _require_rdkit()
    if n_bits is None:
        n_bits = int(bitvect.GetNumBits())
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, arr)
    return arr


def morgan_fingerprint(
    smiles: str,
    *,
    radius: int = 2,
    n_bits: int = 2048,
    use_chirality: bool = True,
) -> np.ndarray:
    """Return an ECFP/Morgan bit fingerprint for a SMILES string."""

    Chem, _, AllChem, _, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius,
        nBits=n_bits,
        useChirality=use_chirality,
    )
    return _bitvect_to_numpy(fp, n_bits=n_bits)


def maccs_keys(smiles: str) -> np.ndarray:
    """Return the public MACCS structural keys for a SMILES string."""

    Chem, _, _, _, MACCSkeys = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return _bitvect_to_numpy(MACCSkeys.GenMACCSKeys(mol))


def rdkit_numeric_descriptors(smiles: str) -> np.ndarray:
    """Return RDKit's numeric molecular descriptor vector for a SMILES string."""

    Chem, _, _, Descriptors, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    values = [func(mol) for _, func in Descriptors._descList]
    return np.asarray(values, dtype=np.float32)


def drfp_reaction_fingerprint(
    reaction_smiles: str | Iterable[str],
    *,
    n_bits: int = 2048,
    radius: int = 3,
) -> np.ndarray:
    """Return DRFP reaction fingerprints for one or more reaction SMILES."""

    try:
        from drfp import DrfpEncoder
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "DRFP is required for reaction fingerprints. Install `chem-jepa[chem]`."
        ) from exc

    single = isinstance(reaction_smiles, str)
    reactions = [reaction_smiles] if single else list(reaction_smiles)
    encoded = DrfpEncoder.encode(reactions, n_folded_length=n_bits, radius=radius)
    arr = np.asarray(encoded, dtype=np.float32)
    return arr[0] if single else arr
