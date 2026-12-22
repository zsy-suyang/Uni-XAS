# Pretrained & Task Checkpoints

All pretrained structure-backbone weights and trained Uni-XAS task checkpoints are hosted on Hugging Face:

- **Model Repository:** [zsysuyang/Uni-XAS](https://huggingface.co/zsysuyang/Uni-XAS)

## Download

```bash
huggingface-cli download zsysuyang/Uni-XAS \
    --repo-type model \
    --local-dir ./weights
```

## Expected Directory Layout

```text
weights/
├── pretraining_inorganic_crystal.pt    # Pretrained inorganic-crystal structure encoder backbone
├── pretraining_inorganic_crystal.txt   # Atom vocabulary for the pretrained backbone
├── xaslip/
│   ├── best_score.pth                  # Stage 1: XASLip alignment checkpoint (best bidirectional MRR)
│   └── best_loss.pth                   # Stage 1: XASLip alignment checkpoint (best loss)
├── forward/
│   ├── best_score.pth                  # Stage 2: Forward anchored absolute-spectrum predictor (best R²(I))
│   └── best_loss.pth                   # Stage 2: Forward predictor (best loss)
├── inverse/
│   ├── best_score.pth                  # Stage 2: Inverse PR-Flow local-structure generator (best OT-RMSD)
│   └── best_loss.pth                   # Stage 2: Inverse generator (best loss)
└── README.md
```

> **Note on Self-Contained Inference:** Both `forward/best_score.pth` and `inverse/best_score.pth` embed their frozen Stage-1 structure and spectrum encoder weights inside the checkpoint state dictionary. You do **not** need a separate Stage-1 checkpoint to run forward or inverse evaluation (`testing/forward_test.py`, `testing/inverse_test.py`). When retraining Stage-2 models from scratch via `main.py`, `config/forward.yml` and `config/inverse.yml` initialize from `./weights/xaslip/best_score.pth`.
