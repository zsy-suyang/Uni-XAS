# Dataset Structure and Availability Note

This directory serves as the structural reference and data-loading guide for the Uni-XAS multi-modal benchmark datasets.

## 1. The Full Benchmark

The complete Uni-XAS benchmark used in our experiments is meticulously built from paired structure-spectrum samples. It is designed to support three coupled tasks seamlessly:
- Cross-modal retrieval alignment
- Forward absolute-spectrum prediction
- Inverse local-structure generation

Detailed documentation regarding benchmark construction, filtering criteria, data split protocols, and strict leakage-control mechanisms can be found in the `Supplementary Information for Uni-XAS.pdf`.

**Note:** *Strictly due to the 50MB anonymous upload limit of the submission system, the full large-scale LMDB files are omitted from this review package.*

## 2. Expected Split Layout (For Full Execution)

The reviewer-facing configuration files (located in `src/config/`) assume the
dataset root follows the layout below. In the current package, the held-out
evaluation split is referred to by the legacy code name `valid.lmdb`; this is
the same split used for the final reported paper metrics.

For clarity, the training-side monitoring used for checkpoint selection was not
materialized as a separate reviewer-facing LMDB in this compact bundle. The
shipped layout therefore distinguishes only the training split and the fixed
held-out evaluation split.

```text
<DATASET_ROOT>/
  ├── local_structure_by_dis_5/
  │   ├── train.lmdb
  │   └── valid.lmdb
  ├── ...

（coming soon）