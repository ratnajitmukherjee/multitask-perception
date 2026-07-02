---
name: Project Status and Phase Tracking
description: Current development phase, what is complete, what is in progress, and what is next — updated 2026-07-03
type: project
---

**Last updated:** 2026-07-03

**Phase 1: Infrastructure Setup — COMPLETE**
- Project structure, core model architecture (MultitaskPerceptionModel)
- 3 backbones implemented (HarDNet, VoVNet, MobileNetV3)
- Configuration system (YACS), Docker support, Poetry environment
- Placeholder heads created

**Phase 2: Migration from Old Codebase — COMPLETE**
- Detection heads (NanoDet, CenterNet) ported and config-migrated
- Solver, losses, layers modules ported
- **Config schema migration DONE (Option A — forward)**: commit `97fc8cf` on 2026-04-14
- **SSD dead code removed** in same commit
- GitHub Wiki published (7 pages), CLAUDE.md added, Obsidian vault updated

**Segmentation Heads Execution (branch `feature/segmentation-heads`) — IN PROGRESS**
See [project_segmentation_heads_plan.md](project_segmentation_heads_plan.md) for the full plan + wave tracker.
- **Wave 0 (Foundation) — DONE 2026-07-03, commit `27a0fc5`:**
  - HarDNet68/85 + VoVNet27-slim/39 rewritten paper-faithful; all 6 backbones emit C2–C5 at strides (4,8,16,32); MobileNetV3 d-li14-compatible with ImageNet pretrained loading
  - Device-agnostic: zero `.cuda()` calls left in runtime code; Container.get() added
  - Detection wiring: CenterNet on C5, stride-derived targets, ONNX stubs raise; NanoDet PAN selects C3–C5 by stride
  - Seg head sub-configs (deeplabv3/segformer/espnetv2) merged in train/test/infer
  - 29 YAML configs on 4-tuple OUT_CHANNELS (3 invalid-backbone configs deleted, mobilenet_v2 → v3_large)
  - Verified: 12/12 backbone matrix, 29/29 configs, CenterNet+NanoDet eval/train smoke pass
- **Wave 1 (real seg heads) — DONE 2026-07-03, commit `a2b8251`:**
  - DeepLabV3Head (VainF-faithful ASPP+decoder), SegFormerHead (all-MLP decode as 1×1 convs), ESPNetV2Head (EdgeNets cascade reusing in-repo EfficientPyrPool/EfficientPWConv)
  - One .py file per head (decode heads only — folders reserved for heads with predictor/loss/postprocess machinery)
  - SegmentationLoss: all-ignored batches → differentiable zero via explicit valid-pixel check; genuine NaNs still propagate
  - Verified: 54/54 head×backbone-tuple×size matrix, seg-only train+eval + multitask eval via build_model
- **Wave 2 (smoke harness) — NEXT**, then Wave 3 (pytest), Wave 4 (QA)
  - Wave 2 notes: train-mode BN needs batch ≥2 (ASPP image-pool). SegFormer YAMLs added 2026-07-03: configs/segmentation/segformer/ (hardnet68/vovnet39 × 512/768, cocoseg)

**Phase 2.5 (old pre-training prerequisites) — absorbed by Wave 0/2:** device-agnostic DONE; MobileNetV3 pretrained DONE (HarDNet URLs known, loading deferred — state_dict kept compatible); smoke test = Wave 2.

**Remaining known issues:**
1. HarDNet/VoVNet pretrained weight loading deferred (MobileNetV3 done; HarDNet official URLs: ping-chao.com, state_dict-compatible)
2. Segmentation heads are placeholder stubs (Wave 1)
3. Depth head not implemented (Phase 5)
4. engine/trainer.py + engine/inference.py broken: wrong model arity, import nonexistent `data.datasets`; trainer double-counts CenterNet loss; MODEL.LOSS_WEIGHTS never applied (flagged for Phase 2.6/3 — smoke harness bypasses engine)

**Pending phases:**
- Phase 3: Dataset preparation (KITTI, nuScenes, BDD100K loaders + pseudo-labeling)
- Phase 4: Training (detection-only → seg-only → multitask)
- Phase 5: Depth integration
- Phase 6: Optimization (hyperparams, compression, ONNX export)
- Phase 7: Video support (temporal module, tracking — 2-3 months out)

**Pre-release cleanup task:** Remove `.claude/memory/` from repo before going public.
