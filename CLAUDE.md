# Multitask Perception - Claude Code Context

## Project
Unified multitask perception system for autonomous driving: object detection + semantic segmentation + monocular depth estimation with a shared backbone. Built by Ratnajit (Engineering Manager at TomTom, 6yr DL experience).

## Current Status (2026-07-27)
Phases 1–2 complete (config schema unified, SSD removed, wiki published). Segmentation-heads Waves 0–2 **MERGED TO MAIN** (PR #1, merge commit `ebd9114`, 2026-07-27; feature branch deleted): paper-faithful C2–C5 backbone pyramid at strides 4/8/16/32 for all 6 backbones, device-agnostic losses, detection wiring, real DeepLabV3+/SegFormer/ESPNetV2 heads (one file per head), `scripts/smoke_test.py` with 143/143 matrix PASS on CPU at 384/512 + vovnet39@768 slice (full 768/1024 sweep deferred to GPU). Naming-convention fixes on branch `fix/configs` (solver/scheduler registry defaults, case-insensitive lookups, YAML casing + OUTPUT_DIRs). **Next: Wave 3** — pytest suite (unit at 128px + integration; reuse smoke-test target builders), then Wave 4 (QA). See `.claude/memory/project_segmentation_heads_plan.md` and Obsidian plan doc for the tracker.

## Config Schema (UNIFIED — NEW)
The codebase uses a single, consistent config schema:
- `TASK.ENABLED = ["detection", "segmentation"]` — list of enabled tasks
- `MODEL.HEADS.DETECTION.NAME = "NanoDet"` — namespaced per-task heads
- `MODEL.HEADS.DETECTION.NUM_CLASSES = 10` — per-head num classes
- `MODEL.HEADS.SEGMENTATION.NAME = "SegFormer"` — segmentation head
- `DATALOADER.*` — no underscore
- `SOLVER.OPTIMIZER = "SGD_optimizer"` — not SOLVER.NAME; registry keys: SGD_optimizer, ADAM_optimizer
- `SOLVER.BASE_LR = 1e-3` — not SOLVER.LR
- `SOLVER.LR_SCHEDULER = "WarmupMultiStepLR"` — not SCHEDULER.TYPE; registry keys: WarmupMultiStepLR, CosineLR, WarmupCosineLR, PolynomialLR
- All NAME lookups (backbone, heads, sub-config merge, collator) are case-insensitive via `.lower()`; YAML convention is lowercase backbone names
- Head-specific keys (CenterNet deconv, NanoDet strides/PAN) come from `head_configs.py` sub-configs and YAMLs via `new_allowed=True`

## Tech Stack
- Python 3.12.12, PyTorch 2.2.0, CUDA 11.8, Poetry 2.3.2
- Config: YACS (yacs.config.CfgNode)
- Hardware: GTX 1080 Ti (11GB VRAM), Lambda Labs RTX 4090 (cloud)

## Package Structure
```
src/multitask_perception/
├── config/          # YACS defaults + head sub-configs (head_configs.py)
├── modeling/
│   ├── model.py     # MultitaskPerceptionModel
│   ├── backbones/   # HarDNet68/85, VoVNet27/39, MobileNetV3 — all emit C2-C5 at strides 4/8/16/32 (MobileNetV3 pretrained works)
│   ├── heads/
│   │   ├── detection/   # CenterNet + NanoDet
│   │   ├── segmentation/ # DeepLabV3Head, ESPNetV2Head, SegFormerHead (REAL, one file per head)
│   │   └── depth/       # NOT IMPLEMENTED
│   ├── losses/      # FocalLoss, SegmentationLoss
│   └── layers/      # ESPNetV2 utils, SeparableConv, EfficientPyrPool
├── engine/          # trainer.py, inference.py (WORKING — fixed arity, LOSS_WEIGHTS, COCO eval)
├── data/            # build.py, transforms, samplers, datasets/ (COCODataset + catalog: bdd100k_train/val, coco_2017_*; root = DATASETS.PATH or MTP_DATASETS_ROOT or ./datasets)
├── solver/          # SGD, Adam, LR schedulers
├── structures/      # Container class (dict-like, NOT ONNX-compatible)
└── utils/           # checkpoint, metrics, distributed, NMS, registry
```

## Entry Points (root level)
- `train.py` — Training with distributed support
- `test.py` — Evaluation with FLOPs/speed benchmarking
- `infer.py` — Single image/directory inference

## Key Design Patterns
- Registry pattern for backbones, heads, optimizers, schedulers
- Config-driven: YAML + CLI overrides, head sub-configs merged at startup
- Container class wraps detection outputs (boxes, labels, scores)
- Heads return (output, loss_dict) in training, (detections, {}) in inference
- `_get_task_type(cfg)` helper derives legacy task string from TASK.ENABLED list

## Documentation
- **GitHub Wiki:** https://github.com/ratnajitmukherjee/multitask-perception/wiki (7 pages: Architecture, Config, Getting Started, Structure, Training, Roadmap)
- **Obsidian Vault:** `~/Documents/Obsidian Vault/Multitask-Perception/` (PROJECT_OVERVIEW.md, Config Schema Migration Plan.md)

## Known Issues
1. HarDNet/VoVNet pretrained weight loading deferred (MobileNetV3 done; HarDNet official URLs known, state_dict kept compatible)
2. ~~engine/trainer.py + engine/inference.py broken~~ FIXED on `fix/engine`: real `data/datasets/` package (COCODataset + catalog + pycocotools evaluation), trainer uses correct model arity + `aggregate_loss` (LOSS_WEIGHTS applied, no CenterNet double-count), inference task-aware and CPU-safe. Verified end-to-end: train.py on synthetic BDD100K-layout data (losses converge, checkpoint save/resume, mid-train + final COCO eval, test.py --eval_only). Note: test.py FLOPs counter (non-eval_only path) not re-verified with the 3-tuple model return.
3. Depth head not implemented (Phase 5)
4. ~~Cosmetic: legacy `"HarDNet68"` casing + copy-pasted OUTPUT_DIRs~~ FIXED on `fix/configs`: all YAMLs lowercase, every OUTPUT_DIR = `outputs/<config-name>`

## Claude Memory (Cross-Machine Sync)
- **Location:** `.claude/memory/` — checked into git for cross-machine context
- Contains: user profile, working style feedback, project status, config migration history, doc references
- **REMOVE before making repo public** (pre-release cleanup task)

## Code Style
- Black + isort formatting
- Google-style docstrings
- Type hints (Python 3.12 style)
- snake_case files, PascalCase classes
- Absolute imports preferred: `from multitask_perception.config import ...`
