---
name: project-status-and-phase-tracking
description: "Current development phase, what is complete, what is in progress, and what is next — updated 2026-07-27"
metadata: 
  node_type: memory
  type: project
  originSessionId: 8413a5f2-3d22-45fd-9adb-9cff20084153
---

**Last updated:** 2026-07-27

**Phase 1: Infrastructure Setup — COMPLETE**
**Phase 2: Migration from Old Codebase — COMPLETE** (config schema unified Option A + SSD removal, commit `97fc8cf` 2026-04-14; wiki published)

**Segmentation Heads Execution (branch `feature/segmentation-heads`) — IN PROGRESS**
See [[segmentation-heads-plan]] for full plan + wave tracker.
- **Wave 0 (Foundation) — DONE 2026-07-03, commit `27a0fc5`:**
  - HarDNet68/85 + VoVNet27-slim/39 rewritten paper-faithful (research-verified vs PingoLH and stigma0617 official repos, zero param mismatches); all 6 backbones emit C2–C5 at strides (4,8,16,32); MobileNetV3 d-li14-compatible with ImageNet pretrained loading
  - Device-agnostic: zero `.cuda()` in runtime code; focal loss Variable removed; Container.get() added
  - Detection wiring: CenterNet on C5 (features[-1]), targets = IMAGE_SIZE//4, ONNX stubs raise NotImplementedError; NanoDet PAN selects C3–C5 via BACKBONE_OUT_STRIDES
  - Seg sub-configs (deeplabv3/segformer/espnetv2 + segformer_b0 alias) merged in train/test/infer before merge_from_file
  - 29 YAMLs on 4-tuple OUT_CHANNELS; deleted espnetv2_x1_5/resnet18/vovnet57 configs; mobilenet_v2 → v3_large
  - Bonus fix: empty `centernet/__init__.py` + `nanodet/__init__.py` were breaking the detection dispatcher
  - Verified (Director re-ran independently): 12/12 backbone matrix, 29/29 configs load+freeze, CenterNet+NanoDet eval/train smoke pass
- **Wave 1 (real seg heads) — DONE 2026-07-03, commit `a2b8251`:** DeepLabV3Head/SegFormerHead/ESPNetV2Head, one .py file per head, 54/54 verification matrix, SegmentationLoss all-ignored guard (explicit valid-pixel check, genuine NaNs propagate)
- **SegFormer configs added (`0867c42`):** configs/segmentation/segformer/, hardnet68/vovnet39 × 512/768, all verified load→build→forward
- **Wave 2 (smoke harness) — DONE 2026-07-03/04, commit `da5030b`:** scripts/smoke_test.py (filterable CLI, programmatic configs, JSONL, no engine imports). 143/143 cells PASS on CPU (~31 min): full 384/512 matrix + vovnet39@768 slice, eval-batch 32/train-batch 2. User scope decision: full 768/1024 sweep deferred to 1080 Ti. Target formats for tests: CenterNet = pre-rendered heatmaps + sparse arrays at S//4; NanoDet = per-image numpy xyxy boxes/labels.
- **Wave 3 (pytest suite) — NEXT**, then Wave 4 (QA) — both land as follow-up PR(s) branched from the merged main
- **MERGED TO MAIN 2026-07-27:** user pushed the branch himself (gh active account switched to personal `ratnajitmukherjee`; osxkeychain had been returning the tomtom work account for HTTPS pushes — resolved). PR #1 merged with full 10-commit history (merge commit `ebd9114`), zero conflicts (main hadn't moved). Push-shape decision resolved: full history, no squash. Feature branch deleted after merge (established pattern: clean up merged branches local+remote).
- **Config-naming fixes MERGED 2026-07-27 (PR #2, merge `c18de04`, branch `fix/configs` deleted):** full naming sweep found+fixed: LR_SCHEDULER default "CosineAnnealing" and OPTIMIZER default "AdamW" were never registered (guaranteed KeyError at training) → now WarmupMultiStepLR / SGD_optimizer; make_optimizer/make_lr_scheduler raise ValueError with available keys; det sub_cfg_dict keys lowercased + .lower() lookups in train/test/infer/smoke_test; BatchCollator case-insensitive, dead FCOS branch removed; 6 YAMLs "HarDNet68"→"hardnet68"; all 33 YAMLs OUTPUT_DIR→unique local outputs/<config-name>. Verified: 33/33 YAMLs build solver through entry-point merge flow, smoke slice hardnet68@384 11/11 PASS.
- **Engine FIXED 2026-07-27 (PR #3, branch `fix/engine`, commit `4653758`):** new `data/datasets/` package (COCODataset + DatasetCatalog bdd100k_train/val + pycocotools COCO eval), trainer rewrite (correct 3-tuple model arity, aggregate_loss with LOSS_WEIGHTS + CenterNet dedup, py3.12 collections.abc), task-aware inference, eval collator det-only fix, train.py num_gpus floor. GOTCHA CAUGHT: .gitignore `datasets/` was unanchored and silently excluded the new source package from the commit — now `/datasets/`. Verified end-to-end on synthetic BDD100K-layout data: train 6-iter + 300-iter resume (losses 2.17→1.62, real COCO mAP), test.py --eval_only. NOT verified: test.py FLOPs path, multitask training with real seg data.
- **User TRAINING PLAN (2026-07-28):** BDD100K COCO-format ready; NanoDet on Ubuntu 22.04 + GTX 1080 Ti. Drop dataset at `<root>/bdd100k/{images/100k/{train,val}, annotations/det_{train,val}_coco.json}`, root = DATASETS.PATH / MTP_DATASETS_ROOT / ./datasets. Config: `configs/detection/nanodet/vovnet39_nanodet512_bdd100k.yaml` (10 classes, batch 8, 120k iters). Catalog accepts alternate ann filenames (cocofmt/instances/scalabel layouts).
- **SEG TRAINING PLAN (decided 2026-07-28): Mapillary (Vistas), NOT BDD100K seg.** User will get masks later. Needs: mask-capable dataset loader (COCODataset returns seg_mask=None today), `mapillary_train/val` catalog entries, seg YAML. Seg eval (mIoU confusion matrix) already wired in engine/inference.py. Full next-steps list in Obsidian plan doc "Next Steps" section.
- **PR #3 (fix/engine) MERGED 2026-07-28** (merge commit `4bef08f`, fast-forward, zero conflicts; branch deleted local+remote). `origin/main` now contains everything: Waves 0–2, config-naming fixes, working training engine + BDD100K config. GPU machine can pull main and train.
- Operational: Director owns long background runs (subagent background shells die with their turn)

**Why:** Wave 0 was the blocker for everything — broken backbone pyramid meant no head could train. Now the C2–C5 contract is verified and detection actually runs forward/backward on CPU.

**How to apply:** Wave 1 workers each own exactly one head file (deeplabv3.py, segformer.py, espnetv2.py) — zero shared files. Backbone contract: `forward -> [C2,C3,C4,C5]`, `out_channels` 4-tuple, strides (4,8,16,32).

**Old Phase 2.5 absorbed by Wave 0/2:** device-agnostic DONE; MobileNetV3 pretrained DONE; HarDNet pretrained URLs known (ping-chao.com, hardnet68-5d684880.pth / hardnet85-a28faa00.pth), state_dict layout kept compatible, loading deferred; smoke test = Wave 2.

**Remaining known issues:**
1. HarDNet/VoVNet pretrained loading deferred (state_dict-compatible, URLs known)
2. Depth head not implemented (Phase 5)
4. engine/trainer.py + engine/inference.py broken (wrong arity, nonexistent `data.datasets` import); trainer double-counts CenterNet loss; MODEL.LOSS_WEIGHTS never applied — flagged, out of wave scope

**Pending phases:** Phase 3 dataset prep → Phase 4 training → Phase 5 depth → Phase 6 optimization (+ remove `.claude/memory/` pre-release) → Phase 7 video.
