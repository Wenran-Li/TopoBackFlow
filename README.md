# TopoBackFlow

**Hierarchical and Time-Adaptive Topology Conditioning for SE(3) Protein Backbone Generation**

TopoBackFlow extends FrameFlow with hierarchical structural conditioning
for protein backbone generation.

The method combines:

- Residue-level secondary-structure conditioning (H/E/C).
- SSE graph-to-node conditioning.
- SSE graph-to-pair conditioning.
- Explicit SSE contact and coarse orientation relations.

The research investigates three complementary dimensions of structural conditioning: placement (residue, graph-to-node, graph-to-pair), information content (contacts and relative orientations), and inference-time allocation of explicit SSE-pair features.

## Method

Protein backbones are represented as residue-level rigid frames in SE(3).

Secondary-structure annotations are obtained using simplified DSSP
through MDTraj.

The encoded residue labels are:

| Label | Meaning | Encoding |
| --- | --- | --- |
| H | Helix | 0 |
| E | Strand | 1 |
| C | Coil | 2 |
| Unknown | Invalid or unavailable | -1 |

SSEs are constructed from contiguous helix and strand segments.

For each SSE, a principal axis is estimated using PCA of C-alpha
coordinates. Its direction is aligned from the N-terminus toward the
C-terminus.

For valid SSE axes, relative orientation is classified using the
signed cosine similarity:

- Parallel: cosine >= 0.7
- Antiparallel: cosine <= -0.7
- Other: otherwise
- Unknown: invalid SSE axis

Spatial contacts connect nonadjacent SSEs when their minimum
inter-residue C-alpha distance is at most 8 Angstrom.

## Experimental variants

- M1: residue-level H/E/C conditioning.
- M2: hierarchical graph-to-node conditioning.
- M3: explicit SSE graph-to-pair conditioning.
- M3 None: SSE pair relations removed.
- M3 Shuffled: SSE pair relations shuffled.
- M3 Correct: correct SSE pair relations.
- E7, E20, E30: hierarchical fine-tuning checkpoints.
- E20 orientation ablation: correct versus unknown orientation labels.
- E20 pair-strength ablation: gamma = 0, 0.5, 1.

## Evaluation datasets

### Original validation profiles

The original validation evaluation comprises 40 conditioning profiles,
with five generated backbones per profile (200 total).

These profiles were sampled from the fine-tuning-derived data pool
and are not an independent held-out test set.

### Benchmark provenance

The historical radius-of-gyration-shift evaluation and the newly frozen
40-profile benchmark are distinct datasets. The newer protocol excludes
PDB identifiers and assigned cluster memberships overlapping reconstructed
fine-tuning pools, with a separate sequence-similarity audit.
Cluster separation does not establish independence from pretraining.
The newer benchmark manifest and experimental scripts require synchronization
from the experiment workspace before this repository constitutes a complete
reproduction package.

## Structural evaluation

The evaluation includes:

- DSSP accuracy and macro-F1.
- SSE contact precision, recall, and F1.
- SSE relative-orientation accuracy.

## Backbone designability

The downstream evaluation uses:

1. ProteinMPNN sequence design.
2. ESMFold structure prediction.
3. Structural TM-score comparison (verify the alignment backend for each experiment).
4. Self-consistency TM score (scTM).

For the matched RFdiffusion comparison, 10 sequences are designed
per backbone.

A backbone is considered designable if its maximum scTM exceeds 0.5.

The updated evaluation protocol additionally defines:

- JSR: generated topology satisfaction and at least one self-consistent sequence.
- TPD: at least one sequence simultaneously satisfies self-consistency and target topology after refolding.
- FPSR: generated topology satisfaction and TPD.

All rates use generated backbones as the denominator. The operational
standard thresholds are DSSP accuracy >= 0.80, contact F1 >= 0.50,
orientation accuracy >= 0.60, and scTM > 0.5. These are computational
criteria, not experimental validation.

## Inference-time conditioning

The updated experimental protocol examines constant strengths 1.0, 0.5,
and 0.65, and linear/cosine decay and increase between 0.3 and 1.0.
Only the explicit pair update is modulated; the checkpoint and other
conditioning pathways remain fixed. Dynamic schedules are not established
as universally superior to constant conditioning.

## RFdiffusion comparison

The following table describes the historical reduced-conditioning
comparison on the original validation profiles. A separate newer
protocol uses shared spatial-contact specifications on newly frozen
profiles; it must not be conflated with the historical comparison.

Under reduced conditioning:

| Method | Designability |
| --- | ---: |
| RFdiffusion | 98.5% |
| TopoBackFlow (Reduced + Correct) | 88.5% |
| TopoBackFlow (Reduced + Unknown) | 77.5% |

These results do not establish an architectural advantage over
RFdiffusion because conditioning representations, training histories,
and sampling procedures differ.

## Repository structure

- `configs/`: experiment configuration files.
- `data/`: dataset processing and structural annotations.
- `models/`: conditioned FrameFlow model components.
- `experiments/`: training, inference, and evaluation utilities.
- `analysis/`: analysis scripts and experimental summaries.

Some historical experiments were run using machine-specific paths
and software environments. Their commands should not be assumed
portable without adapting dataset and checkpoint paths.

## Reproducibility status

The manuscript distinguishes original validation results from a
separate frozen benchmark.

For full reproduction, users need the corresponding:

- Model checkpoint.
- Dataset and split manifest.
- Experiment configuration.
- Generated-backbone outputs or generation procedure.
- Structural evaluation scripts.
- ProteinMPNN and ESMFold evaluation dependencies.

Availability of these artifacts should be verified against the
released repository. This README does not claim that every
historical experiment can currently be reproduced with one command.

## Citation

TopoBackFlow is a research project under development. Please use the
appropriate manuscript citation when available.

## Acknowledgment

TopoBackFlow builds upon the FrameFlow framework and uses
established tools including MDTraj, ProteinMPNN, ESMFold,
US-align, and Foldseek.
