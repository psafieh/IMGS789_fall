# Evaluating and Mitigating the Synthetic-to-Real Domain Gap in Maritime Search-and-Rescue Detection

Code accompanying the IMGS-789 final project report (Peter Safieh, RIT Chester F. Carlson Center for Imaging Science, advised by Dr. Dimah Dera).

The project trains a YOLO11x detector on a synthetic, non-maritime human-detection dataset (C2A) with built-in corruption robustness (haze, low contrast, sun glint), then evaluates and fine-tunes it against real and synthetic maritime datasets (AFO, SeaDronesSee, SynBASe) to measure the synthetic-to-real domain gap, catastrophic forgetting under real-data fine-tuning, and whether synthetic rehearsal mitigates that forgetting without destroying corruption robustness.

## Repository layout

```
src/
  data_prep/    dataset conversion, filtering, train/val/test splitting, and
                fine-tuning pool construction (AFO, SDS, Combined, Mixed,
                SynBASe-corrupted test sets)
  training/     the zero-shot C2A pretraining script and the five
                fine-tuning variants (AFO-ft, SDS-ft, Combined-ft,
                Mixed-ft, SynBASe-ft)
  evaluation/   cross-domain evaluation (24-cell mAP50 matrix), PR-curve
                collection, and result logging
  corruption/   the corrupted-C2A-test-set retest used to check whether
                rehearsal preserves corruption robustness

configs/        args.yaml (full Ultralytics training configuration) and
                results.csv for each of the six reported models:
                  yolo11x_uniform_robust   (zero-shot baseline)
                  afo_finetune_v1          (AFO-ft)
                  sds_finetune_v1-2        (SDS-ft)
                  combined_finetune_v1-2   (Combined-ft)
                  mixed_finetune_v2        (Mixed-ft)
                  synbase_uniform_robust   (SynBASe-ft)
```

## Notes on the code

These are research scripts written for one specific training environment (a lab GPU server), not a packaged library. Dataset and output paths are hardcoded as absolute paths rather than parameterized, since the scripts were never intended to run outside that environment. They are included here for transparency and reproducibility of the reported methodology, not as a turnkey pipeline — reproducing a result requires adjusting the hardcoded paths in the relevant script to point at your own copies of the AFO, SeaDronesSee, SynBASe, and C2A datasets.

Model checkpoints (`.pt` weights) are not included in this repository; only the training/evaluation code and the recorded Ultralytics run configurations (`args.yaml`) and metrics (`results.csv`) are provided.

## Report

The full written report (methods, results, discussion) is available at: `[link to report, if hosted alongside this repo]`.
