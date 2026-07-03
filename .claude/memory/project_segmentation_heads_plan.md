---
name: segmentation-heads-plan
description: Approved plan (2026-07-02) for real seg heads + C2-C5 backbone rewrite — wave tracker and key decisions
metadata: 
  node_type: memory
  type: project
  originSessionId: 241d2bb0-bbb4-4e6f-ab10-904e7aa08440
---

**Approved 2026-07-02.** Full plan lives in Obsidian: `~/Documents/Obsidian Vault/Multitask-Perception/Segmentation Heads Implementation Plan.md` (also `~/.claude/plans/ok-claude-i-want-happy-quiche.md`, and a copy goes into in-repo `.claude/memory/` once the feature branch exists).

**Why:** Seg heads (DeepLabV3+/SegFormer/ESPNetV2) are stubs, AND the backbone pyramid is broken — VERIFIED BY EXECUTION 2026-07-02: HarDNet68 forward pass crashes outright (IndexError — HarDBlock builds one flat `links` list shared across layers, layer 0 indexes outputs not yet computed); VoVNet39 runs but emits 5 features at strides [2,2,4,8,16] (no stride-32 level, stem stride 2 instead of paper's stride-4 3-conv stem). The repo backbones are Phase-1 scaffold look-alikes, NOT the real architectures the user trained in the old codebase (paper arXiv 2208.10895) — heads/configs were ported from that old codebase and expect the real backbones' contract (CenterNet BACKBONE_FEATURE:16 = stride-32 map; deconv sized for OUT_CHANNELS[-1]=1024 but fed 64-ch features[0]). User's mental model (confirmed with him): spatial/stride mismatch + channel-depth mismatch + one plain logic bug. So the Wave-0 rewrite RESTORES what he trained, it doesn't replace it.

**Key decisions (user-confirmed):**
- Rewrite HarDNet/VoVNet paper-faithful → all 6 backbones emit C2–C5 at strides (4,8,16,32); heads adapt via config. User initially wanted "heads adapt to current deep features" but accepted the pyramid rewrite after memory math (7GB single activation at batch 32) and receptive-field analysis (~90px without downsampling).
- New out_channels: hardnet68 (128,320,640,1024); hardnet85 (192,320,720,1280); vovnet27_slim (128,256,384,512); vovnet39 (256,512,768,1024).
- Seg heads written from scratch in-repo (NO torchvision/smp imports); ESPNetV2 head reuses already-ported EfficientPyrPool/EfficientPWConv layers.
- Smoke matrix: 384/512/768 (1024 works by construction, not verified — it's "just a smoke test"; real training later on Linux 1080 Ti, so device-agnostic code is mandatory).
- Git: branch `feature/segmentation-heads`, one conventional commit per wave, no push unless asked.
- Agent org (user-mandated): Director (main session) → ONE Opus manager per wave → Sonnet workers do research AND implementation (user explicitly rejected 3 Opus managers for Wave 1 — Opus manages/reviews, Sonnets execute). Wave 0 owns all shared files; Wave 1 = 1 Opus manager + 3 parallel Sonnets, one per head file, zero shared files.

**Wave tracker (update after every wave):**
- [x] Step 0: plan persisted to Obsidian + memory (2026-07-02)
- [x] Wave 0: foundation — DONE 2026-07-03, commit `27a0fc5` on `feature/segmentation-heads`. 12/12 backbone matrix PASS, 29/29 configs load, CenterNet+NanoDet eval/train smoke PASS. Research confirmed all plan params vs official repos. Bonus fix: empty `centernet/__init__.py`+`nanodet/__init__.py` broke detection dispatcher. HarDNet pretrained URLs known (ping-chao.com), state_dict-compatible, loading deferred.
- [x] Wave 1: DeepLabV3+, SegFormer, ESPNetV2 heads — DONE 2026-07-03, commit `a2b8251`. One .py file per head (Director decision: decode heads only, no folders). Classes: DeepLabV3Head/SegFormerHead/ESPNetV2Head. 54/54 verification matrix. SegmentationLoss: all-ignored batches → differentiable zero via explicit valid-pixel check (NOT a broad isfinite guard — genuine NaNs must propagate). Wave 2 notes: train-mode BN requires batch ≥2 (ASPP image-pool). SegFormer YAMLs added (configs/segmentation/segformer/, hardnet68/vovnet39 × 512/768).
- [x] Wave 2: scripts/smoke_test.py + matrix pass — DONE 2026-07-03, commit `da5030b`. 143/143 cells PASS on CPU (full 384/512 matrix + vovnet39@768 slice; eval-batch 32, train-batch 2). User scope decision: full 768 sweep deferred to GPU (divisible-by-32 sizes exercise identical paths). Target formats for Wave 3 tests: CenterNet = pre-rendered heatmaps + sparse arrays at S//4 (see make_centernet_targets); NanoDet = per-image numpy xyxy boxes/labels (see make_nanodet_targets). Director owns long background runs (subagent background shells die with their turn).
- [ ] Wave 3: tests/ suite (none exists today) + green run
- [ ] Wave 4: QA (black/isort/flake8/mypy) + re-verify

**Flagged pre-existing breakage (out of scope, don't forget):** engine/trainer.py + engine/inference.py call model with wrong arity and import nonexistent `data.datasets` (train.py/test.py broken today); trainer double-counts CenterNet loss; MODEL.LOSS_WEIGHTS never applied. See [[project-status-and-phase-tracking]].
