# CHEM-JEPA

CHEM-JEPA is a work-in-progress research scaffold for learning a structured latent
space of chemical reactions. The goal is to align experimental reaction profiles,
cheminformatic descriptors, reaction matrices, and microkinetic information in a
joint embedding space where chemical similarity reflects actual reaction behavior.

The project is inspired by LeJEPA and LeWorldModel, especially the idea of simple
encoders, prediction in embedding space, and isotropic Gaussian regularization
without teacher-student networks or stop-gradient heuristics:

- LeJEPA: <https://arxiv.org/abs/2511.08544>
- LeWorldModel: <https://arxiv.org/abs/2603.19312>

This repository is intentionally early-stage. The current code is a compact
prototype intended to make experiments easy to extend, not a finished benchmark.

## Research Direction

The central hypothesis is that chemical reasoning can be encouraged in a shared
reaction latent space by training multiple views of the same reaction to agree:

- concentration profiles across temperature, residence time, equivalence ratio,
  or other experimental conditions
- molecular and reaction descriptors from SMILES, fingerprints, and RDKit
  descriptors
- stoichiometric reaction matrices and kinetic parameters
- future microkinetic or mechanistic model outputs

Once learned, the latent space can condition downstream predictors. Example tasks:

- predict the concentration of a species at an unrecorded temperature or residence
  time
- infer plausible reaction mechanisms from partial concentration profiles
- compare reactions by learned kinetic and mechanistic similarity
- enrich descriptor-only reactions with latent structure from observed profiles

## Architecture Sketch

```mermaid
flowchart LR
    concentrationProfile["Concentration profile"] --> obsEncoder[ObservationBiDimEncoder]
    smilesDescriptors["SMILES and fingerprints"] --> descEncoder[DescriptorEncoder]
    reactionMatrix["Reaction matrix and kinetic params"] --> matrixEncoder[ReactionMatrixEncoder]
    obsEncoder --> latentSpace["Shared reaction latent space"]
    descEncoder --> latentSpace
    matrixEncoder --> latentSpace
    latentSpace --> latentPredictor[LatentPredictor]
    queryVars["Species, time, temperature"] --> latentPredictor
    latentPredictor --> taskOutput["Latent target or concentration"]
```

The initial model includes:

- `ObservationBiDimEncoder` for condition grids and concentration profiles
- `DescriptorEncoder` for vector descriptors such as Morgan/ECFP fingerprints,
  MACCS keys, RDKit descriptors, or DRFP reaction fingerprints
- `ReactionMatrixEncoder` for stoichiometric matrices and optional kinetic
  parameters
- `ChemicalJEPA` for multi-view latent alignment, latent prediction, and SIGReg

## Losses

The first objective is deliberately simple:

- latent MSE aligns matching reaction views in embedding space
- predictor MSE trains latent-to-latent or latent-to-value prediction heads
- SIGReg regularizes latent batches toward an isotropic Gaussian structure

The code keeps contrastive negatives and richer pretraining tasks as extension
points rather than hard-coded assumptions.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python examples/smoke_train.py
```

Optional chemistry descriptor dependencies:

```bash
pip install -e ".[chem,dev]"
```

RDKit is used for Morgan fingerprints, MACCS keys, and numeric descriptors when
available. DRFP can be used for reaction SMILES fingerprints when installed.

## Status

This is a WIP scaffold for continuous research. Near-term work:

- connect real reaction-profile datasets
- add masking for partial observations
- add microkinetic simulation outputs as another view
- evaluate latent nearest neighbors and interpolation behavior
- add downstream predictors for species concentration and mechanism inference
