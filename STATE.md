# STATE.md — read this first

Handoff for a fresh session. Everything here was measured by running it, not
recalled. Where a number could have drifted, the command to re-check it is given.

Last verified: **2026-09-24**

---

## What this repository contains

Three systems, each a complete build. **v2 is the one that works.**

| | v1 | v2 | v3 |
|---|---|---|---|
| Entry point | `desktop_app.py` | `desktop_app_v2.py` | `python -m v3.dashboard` |
| Signals | float vectors | float vectors | binary spikes |
| Time | single pass | 12 timesteps | 300 ms at 1 ms |
| Learning | backprop | backprop | local plasticity only |
| Status | superseded | **trained, working** | runs, does not learn |
| Checks | 82 | 115 | 27 |

v1 and v2 share `modules/`. **v3 is a clean fork in `v3/` and touches nothing else.**

---

## v2.B -- a fourth build (first 2026-09-24, rebuilt 2026-09-27)

Self-contained in `v2b/`, like v3. Frozen open-weight networks placed by anatomy:
SigLIP 2 So400m vision split into OCCIPITAL (blocks 1-13) and the VENTRAL STREAM
(14-27, ending in IT); Depth Anything V2 Small as PARIETAL; LAION CLAP as TEMPORAL
(auditory cortex), whose sound lexicon reaches frontal over the ARCUATE
FASCICULUS; SigLIP 2 text as FRONTAL, holding 1,629 names (CIFAR-100 + ImageNet,
ESC-50 + AudioSet). A 3.30M trained circuit: thalamus (+TRN), dorsal stream, STS,
POT in a 3-pass loop with frontal; a hippocampus with a 339,364-key store, a CA1
vote whose share of the answer a trained comparator sets per input (see the
2026-12-11 section at the end), and directly matched taught episodes; an
amygdala that hears cortex and hippocampus and gates motor (GO / HOLD +
confidence). No language model. Write-up: `v2b/README.md`; teaching: `v2b/LEARN.md`.

The block below is round 6, kept for history; the deployed model's numbers are in
the last section of this file.

```
v2.B test accuracy        images 91.2%  (CIFAR-100, 10,000)
                          images 87.9%  (Tiny-ImageNet, 10,000, 200 classes)
                          images 84.4%  (ImageNet photos, 7,820, 782 classes; untrained 69.7%)
                          sounds 87.5%  (ESC-50 fold 5, 400; was 95.2% before AudioSet/FSD50K)
                          sounds 35.2%  (AudioSet eval, 4,000, 429 names; untrained 20.1%)
                          sounds 65.8%  (FSD50K eval, 4,000, 167 names; untrained 39.2%)
                          never-trained 77.4%  (Imagenette -- a development set now)
training data             178,792 pictures (CIFAR, Tiny, 782 ImageNet classes as photos)
                          + 58,209 sounds (ESC-50, AudioSet bal.+unbal., FSD50K);
                          16 epochs with label smoothing 0.1 + 10% feature dropout
                          (round 6: pooled validation 81.8% -> 82.3%; more data alone
                          had stopped paying). Best epoch 16.
expertise                 cautious keep 0.25 answers; a stored (familiar) answer is re-read
                          at 0.60, chosen on validation. Memory trust 0.075.
taught episodes           fire at >= 0.975 similarity (measured per model: q99.5 of
                          same-class, different-item similarity); 0.80 renamed a whole class
trade-off, chosen on val  ESC-50 -7 points for +20 / +27 on the broad sound tests;
                          (that ESC-50-only model was removed in the 2026-10-26 cleanup)
CIFAR-only on Tiny-ImageNet  33.0%, BELOW zero-shot 56.8% (see v2b/README.md finding 5)
amygdala                  answers 97% of images at 93.1%; holds back 3% that are 37.8% right
v2.B checks               43 pass, 0 fail (2026-12-24)
```

```bash
python -m v2b.dashboard         # 9 tabs + SYSTEM panel; --model TAG for a candidate
python -m v2b.verify_v2b        # 43 checks
python -m v2b.train --watch     # ~2.5 h train (cache 58 GB), live window
python -m v2b.train --refit     # reuse the cortex; redo memory/expertise/amygdala (~20 min)
python -m v2b.diagnose          # error breakdown per test set
python -m v2b.monitor           # the live window on its own
python -m v2b.lessons 1         # ...7
```

**Round 7 (2026-10-26) -- trained, NOT promoted.** More diverse data: 88 more
photos per ImageNet class (68,691 after copies), 33,672 renditions (ImageNet-R art,
cartoons, origami, toys...; ImageNet-Sketch), 9,075 VGGSound clips -- 281,155
pictures, 348,439 memories. The cache went int8 to make room (occ/it/par grids,
16 outlier channels kept at fp16; deployed model re-scored on it: CIFAR 89.01 vs
89.02, ImageNet 81.48 vs 81.51, sounds identical). Validation and every round-6 test
unchanged. Training copies of any val/test picture were dropped, mirrored ones too
(ImageNet-R/Sketch hold left-right flipped copies at cosine 0.965-0.97; renditions
use a 0.93 bar, read off contact sheets).

```
                     round 6   round 7 (candidate)
pooled validation     82.28     82.09   <- lower: not promoted (rule: choose on validation)
  val images/sounds   88.03/54.59  88.07/53.14 (cortex, best epoch)
CIFAR-100             91.24     90.82
Tiny-ImageNet         87.88     87.80
ImageNet photos       84.40     86.10
ImageNet-R (6,041)    78.20*    94.22   (* round 6 cortex; untrained 68.6)
ImageNet-Sketch(2,829) 68.12*   75.54   (* round 6 cortex; untrained 61.4)
ESC-50                87.50     86.75
AudioSet              35.23     34.55
FSD50K                65.78     64.00
never-trained (dev)   77.35     74.40
```

Renditions +16 / +7 and ImageNet photos +1.7 are what the new data paid for;
VGGSound did not help any sound test (validation sounds -1.45) and the
never-trained dev set fell 3 points. Candidate: `checkpoints/v2b_candidate.pt` +
`v2b_memory_candidate.npz`, record `results/v2b_train_candidate.json`, round-6
baseline on the new tests `results/v2b_round7_baseline.json`. Try it with
`python -m v2b.dashboard --candidate`. Promoting it is a judgement call (diversity
vs the pre-registered rule), left to the user.

`checkpoints/v2b.pt` and `checkpoints/v2b_memory.npz` are what the dashboard loads;
the checkpoint refuses to load into different networks. `data/v2b_cache/` (58 GB)
is rebuildable. `data/ESC-50-master/` is CC BY-NC. `v2b/memory/` holds what the
user taught it and is gitignored.

**v2.B traps.** Hugging Face was measured at ~54 KB/s on 2026-09-27 and its
default transfer backend stalled at 0 bytes; `HF_HUB_DISABLE_XET=1` fixed it.
New downloads then failed with WinError 1314 (no symlink privilege): patch
`huggingface_hub.file_download.are_symlinks_supported` to return False before
downloading. CLAP ships only `pytorch_model.bin` -- a safetensors-only filter
silently skips its weights. fast.ai's Imagenette bucket ran at 12 KB/s; the
Hugging Face copy `johnowhitaker/imagenette2-320` works. Models load local-first.

---

## Verified numbers

```
v2 held-out accuracy      image 59.3%  (chance 1%)
                          text  66.0%  (chance 5%)
                          audio 100%   (chance 16.7%)
                          sensor 54.5% (chance 25%)
v2 training               25 epochs, 868,800 examples, 200.6 min
v2 gradient coverage      334 / 334 trainable tensors
v2 gates                  115 pass, 0 fail
v1 gates                   82 pass, 0 fail

v3 neurons                12,416 across 39 populations
v3 synapses               2,057,362
v3 gates                   27 pass, 0 fail
v3 development            cortex 6.1-6.4 Hz (target 5), GPi 60.98 Hz (target 60)
v3 held-out accuracy      5.0%  (chance 20%)  <- does not learn
```

Re-check with:

```bash
python status.py            # is v2 trained, what can this machine decode
python verify_v2.py         # 115 checks
python -m v3.verify_v3      # 27 checks
python contribution.py      # per-lobe contribution to accuracy
```

---

## Checkpoints

| File | What | Keep? |
|---|---|---|
| `checkpoints/cortex_v2.pt` | **the working v2 model** | yes — this is the product |
| `checkpoints/cortex_v2.prev.pt` | previous v2, 0.3 pts better, trained under a dopamine bug | backup |
| `checkpoints/v3_developed.pt` | v3 after development, before any task | the one the dashboard loads |
| `checkpoints/brain_v3.pt` | v3 after the failed training run | **pathological — do not use** |
| `checkpoints/brain.pt` | v1 | stale; v1 will refuse it (architecture hash) |

`brain_v3.pt` has GPi at 1.1 Hz instead of its tonic 60, and the gate's effect is
inverted. `v3/console.py` therefore takes `prefer="developed"` and the dashboard
uses it.

---

## The two findings worth publishing

**1. Displacement is not contribution.** Frontal cortex, ablated two ways:

```
state displacement when removed   142.1%   <- largest of any module in the system
accuracy cost when removed         +0.4    <- removing it HELPS
```

Cutting the arcuate fasciculus is the same story: state moves 134%, accuracy costs
0.0 points. Every module here passes a gradient-coverage check and an ablation sweep
on displacement. Frontal passes both and contributes nothing to the answer.

A likely cause is structural: the readout concatenates all four lobes, so frontal's
job of integrating them is done twice and the readout's copy wins.

**2. A biologically honest gate prevents learning.** In v3, two requirements taken
straight from the biology are in direct conflict:

- The basal ganglia gate must be authoritative — tonically active, everything vetoed
  by default. This is the entire reason v3 exists rather than v2.
- An untrained brain must be able to act, or reward learning has nothing to reinforce.

At full gate strength motor cortex reaches 19 Hz against a 40 Hz threshold: **0
decisions in 8 trials**, and 0% decided for 18 of 30 epochs. Weaken the gate enough
to permit action and it stops controlling the output (open 27.9 Hz vs shut 29.6 Hz)
— which is v2's problem returned.

The class signal is not the issue. Traced stage by stage, between-class spread over
within-class spread:

```
input rates 0.5447 -> LGN 0.3767 -> occipital 0.3208 -> parietal 0.3399
-> temporal 0.2963 -> frontal 0.2958 -> motor 0.2732
```

It reaches motor cortex. The failure is credit assignment from a single scalar
through a deep spiking network — an open research problem, not a defect.

---

## What is NOT true, despite appearances

- **v2 is not image-only.** It takes text, image, audio, video and sensor, and all
  9 input combinations are verified. Text is its *best* modality (66.0%).
- **v3 is not multimodal in practice.** All four thalamic nuclei are wired
  (LGN/MGN/pulvinar/VPL) with their radiations, but every script only ever feeds
  LGN. Text and audio are untested in v3.
- **v3 is not a chatbot and cannot be made into one at this scale.** Qwen was removed
  deliberately, both the external language module and the decoder layer inside
  frontal. Nothing replaced it.
- **The monolith comparison is stale.** The last matched-scale run predates the
  current v2 and has not been rerun. No claim is made about it.

---

## Traps that have already cost time

**`ps aux` in Git Bash does not see native Windows processes.** It returns nothing
for a running `python.exe` and a liveness check built on it always reports zero.
Acting on that produced three concurrent training runs competing for a machine with
1.25 GB free. Use PowerShell instead:

```powershell
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Select ProcessId,CommandLine
```

**Do not run GPU work while training.** A 6 GB card plus the user's own dashboard
(~3.7 GB) leaves little headroom; a concurrent check killed a v2 run at epoch 4.

**Training can make a checkpoint worse.** A run that spends most epochs unable to act
leaves homeostasis pushing on a network that never responds. Check the tonic GPi rate
before trusting a v3 checkpoint.

**Freezing parameters does not freeze BatchNorm buffers.** `requires_grad = False`
stops gradients and does nothing to running statistics. In v2 this silently
overwrote a frozen ResNet's ImageNet statistics with cortical state: image accuracy
**1.8%**, fixed to **48.1%** by forcing teachers to stay in eval mode. Nothing in the
loss curve indicated a problem.

---

## Standing constraints (from the original build spec, still in force)

- `LATENT_DIM` lives in `config.py` only. Never hardcode it.
- Every white-matter connection is a named `Tract` object with its own conduction
  delay — never an anonymous tensor add. Lesion experiments depend on this.
- Basal ganglia output goes to the thalamus, **not** to the output.
- Do not zero-init the BG direct/indirect matrices. Small random init, biases
  +1.5 / −1.5.
- Encoders stay un-pooled: ResNet layer4 keeps its 7×7 grid, MiniLM stays
  token-level, Whisper stays frame-level.
- All pretrained backbones frozen.
- Report gradient coverage **and** ablation delta per module at every gate. Gradient
  coverage alone is not enough — see finding 1.

---

## Open questions

1. **Does frontal earn its place?** Read out from frontal alone and compare. If it
   still contributes nothing, that is a publishable negative result about fusion
   modules in this class of architecture.
2. **Re-run the monolith benchmark** at matched scale so the paper's comparison is
   current. `benchmark_v2.py`, several hours.
3. **Wire text and audio into v3.** The nuclei exist; the encoders and testing do not.
4. **Train an abstain class** on out-of-domain text. v2 currently answers `1+1` with
   a topic label at 98% confidence; margin-based abstention helps but does not fix it.

---

## Commands

```bash
python desktop_app_v2.py          # v2 dashboard — routing map, click any module
python desktop_app_v2.py --selftest
python -m v3.dashboard            # v3 — spike rasters, membrane traces, the gate
python -m v3.console              # v3 without graphics

python status.py                  # trained? decoders present?
python verify_v2.py               # 115 checks
python -m v3.verify_v3            # 27 checks
python contribution.py            # does each lobe do any work
python ablate.py                  # cut each part, measure displacement
python prove.py                   # flow timing, loop closure, robustness

python train_v2.py                # retrain v2, ~3.5 h on this GPU
python -m v3.develop              # v3 finds its operating point, ~15 min
python -m v3.learn                # v3 reward learning, hours, does not converge
```

---

## File map

**v2** — `config.py` holds every constant. `cortex.py` is the 12-step settling loop.
`modules/lobes.py` the four operators, `modules/tracts.py` the 26 wires,
`modules/laminar.py` the L4/L2-3/L5-6 shell, `modules/thalamus_v2.py`,
`modules/basal_ganglia_v2.py`, `modules/limbic.py`, `modules/cerebellum.py`.
`brain_v2.py` assembles it; `perceive()` is the entry point. `train_v2.py`,
`verify_v2.py`, `desktop_app_v2.py`.

**v3** — `v3/config_v3.py` (millivolts and milliseconds), `v3/neurons.py` (the
spiking cell and the PV/SST/VIP microcircuit), `v3/synapses.py` (sparse masks, delay
lines, STDP), `v3/regions.py`, `v3/modulators.py`, `v3/brain_v3.py` (`step()` is one
millisecond), `v3/transduce.py`, `v3/develop.py`, `v3/learn.py`, `v3/verify_v3.py`,
`v3/dashboard.py`, `v3/console.py`.

**Paper** — `paper/main_v2.tex`, `paper/collect_v2.py`.

Every non-obvious decision in the code carries a comment stating the measurement that
forced it. Those comments are the real record; this file is the index.

---

## Reference documents

Published write-ups of this project, in increasing depth:

- *From Units to Spikes* — AI from first principles, then both systems specified
- *One Percept, Twice* — one input followed through v2 and then v3, step by step
- *Spikes and Vectors* — where the architecture matches real neuroanatomy and where
  it does not
- *Four Lobes, Twelve Steps* — v2 explained end to end

Ask the user for the links; they are private artifacts on claude.ai.

### v2.B round 8 -- superseded by round 9 (2026-10-30)

Round 7 minus VGGSound (`TRAIN_ON_VGGSOUND = False`). 281,155 pictures, 339,364
memories, kept epoch 8 of 16. Promoted on validation: 82.39 vs round 6 82.28.
42/42 checks pass. Round 6 kept as `checkpoints/*_round6*`, round 7 as `*_round7*`.

| test | round 6 | round 8 |
|---|---|---|
| CIFAR-100 | 91.2 | 90.7 |
| Tiny-ImageNet | 87.9 | 88.0 |
| ImageNet photos | 84.4 | 86.2 |
| ImageNet-R | 78.2 (cortex) | 93.9 |
| ImageNet-Sketch | 68.1 (cortex) | 75.3 |
| ESC-50 | 87.5 | 89.5 |
| AudioSet | 35.2 | 34.3 |
| FSD50K | 65.8 | 65.1 |
| open vocabulary | 77.35 | 75.1 |

Worse on CIFAR, AudioSet, FSD50K and never-trained classes; the art/sketch gain
is the big one.

### v2.B round 9 -- DEPLOYED (2026-11-02)

Round 8's data, EPOCHS 16 -> 8 (round 8's curve: pictures flat from epoch 4,
sounds peaking at epoch 6, never-trained falling throughout; its kept epoch 8
was taken at high OneCycle learning rate). 110 min of cortex instead of 240.
Kept epoch 8 of 8 -- the annealed end. Validation 82.75 vs round 8 82.39.
Correction keep 0.30 (was 0.25), familiar keep 0.75 (was 0.6). 42/42 checks.
Round 8 kept as `checkpoints/*_round8*`.

| test | round 6 | round 8 | round 9 |
|---|---|---|---|
| CIFAR-100 | 91.2 | 90.7 | 91.4 |
| Tiny-ImageNet | 87.9 | 88.0 | 88.4 |
| ImageNet photos | 84.4 | 86.2 | 86.4 |
| ImageNet-R | 78.2 (cortex) | 93.9 | 94.7 |
| ImageNet-Sketch | 68.1 (cortex) | 75.3 | 75.5 |
| ESC-50 | 87.5 | 89.5 | 89.5 |
| AudioSet | 35.2 | 34.3 | 35.9 |
| FSD50K | 65.8 | 65.1 | 65.9 |
| open vocabulary | 77.35 | 75.1 | 73.3 |

Every test is at or above round 6 except open vocabulary, which fell again
(untrained 79.5). That is the one remaining regression: training trades
never-trained names for trained ones. Next candidate fix: a loss keeping
frontal's scores near the untrained ones on names absent from training --
but it needs an open-vocabulary VALIDATION split to be chosen on, since
Imagenette is the test.

### v2.B round 10 -- NOT deployed (2026-11-26)

Round 9 + Learning without Forgetting (`ZERO_SHOT_KEEP = 1.0`, T 2): KL from
the untrained zero-shot scores on each batch's pictures, applied to the LAST
frontal pass only. Pooled validation 82.58 vs round 9's 82.75 -> not promoted.
Kept as `checkpoints/*_round10*`; `ZERO_SHOT_KEEP` is back to 0 so the next run
reproduces round 9 unless chosen otherwise.

| test | round 9 | round 10 |
|---|---|---|
| CIFAR-100 | 91.4 | 91.2 |
| Tiny-ImageNet | 88.4 | 88.3 |
| ImageNet photos | 86.4 | 86.1 |
| ImageNet-R | 94.7 | 93.2 |
| ImageNet-Sketch | 75.5 | 75.4 |
| ESC-50 | 89.5 | 88.5 |
| AudioSet | 35.9 | 35.8 |
| FSD50K | 65.9 | 66.3 |
| never-trained, cortex | 73.3 | **77.8** (cautious 78.4) |
| never-trained, final | 73.3 | 74.7 |

What it showed:
- The rule works on the cortex: never-trained at full correction ended at 76.8
  (round 9: 42.1), so the chosen keep rose 0.30 -> 0.75 and the cortex alone
  scored 77.8 on never-trained classes (untrained 79.5).
- The hippocampus took most of it back. A cortex closer to zero-shot is weaker
  on trained classes (CIFAR cortex 87.9 vs memory 91.3), so CA1's fitted trust
  rose 0.128 -> 0.233, and memory -- which only holds trained classes -- pulls
  never-trained pictures toward them: 77.8 -> 74.7 final.
- Regularising only the last pass split the loop: CIFAR by pass (cautious
  keep) 91.0, 91.1, **85.4**. Passes 1-2, unconstrained, beat round 9's 89.1;
  pass 3, which answers, is the one held to zero-shot.

### v2.B CA1 comparator (the RAG reader) -- DEPLOYED as r9rag (2026-12-11)

**What changed.** CA1's one global trust (fitted 0.128 for round 9, 0.233 for
round 10) is replaced by a comparator: 10 inputs (closest memory, mean recalled,
familiarity, memory sure, memory spread, cortex sure, cortex margin, cortex =
memory, memory backs cortex, cortex backs memory) -> 16 hidden -> w, and the
answer is the probability mixture (1 - w) x cortex + w x memory (kNN-LM style).
Fitted on validation with 299 of the classes (20%) hidden from the store and
re-recalled (4,515 rows), so it sees what recall looks like when memory cannot
know the answer. The store keeps keys only (fp16, 250 MB vs 858 MB), searched
exactly; faiss and the second copy of the vectors are gone. A probe of 8 stored
vectors is re-keyed at load: if this entorhinal does not reproduce the keys, the
brain says so instead of searching garbage. Round 9's cortex refitted (`--refit
--from deployed --tag r9rag`, 56 min) and round 10's (`r10rag`).

| | round 9 (global trust) | **r9rag (deployed)** | r10rag |
|---|---|---|---|
| pooled validation | 82.75 | 82.66 | 82.59 |
| CIFAR-100 | 91.4 | 91.4 | 91.2 |
| Tiny-ImageNet | 88.4 | 88.5 | 88.0 |
| ImageNet photos | 86.4 | 86.5 | 86.1 |
| ImageNet-R | 94.7 | 94.6 | 93.1 |
| ImageNet-Sketch | 75.5 | 75.4 | 74.9 |
| ESC-50 | 89.5 | 89.2 | 88.5 |
| AudioSet | 35.9 | 35.8 | 35.8 |
| FSD50K | 65.9 | 65.7 | 66.0 |
| never-trained (dev), final | 73.3 | **75.9** | 76.2 |
| memory's share, validation | 0.128 for all | 0.62 (0.04 with the class hidden) | 0.66 (0.09) |

What it showed:
- CA1 learned what it was built to: memory gets 62% of the answer on validation,
  4% when the true class is missing from the store, and 7% on never-trained
  pictures. Memory no longer drags novel things (never-trained cortex 75.9,
  final 75.9).
- Trained tests barely moved (all within 0.3). Where memory is right, cortex is
  mostly right too. The mixture is still not always above the better of the two:
  ImageNet photos 86.5 vs memory alone 86.6; ESC-50 89.2 vs cortex 89.5.
- The +2.6 on never-trained is mostly NOT memory's vote: cortex alone rose
  73.3 -> 75.9 too, because fewer never-trained pictures got the expert re-read
  (26.6% -> 23.9%) after the entorhinal and familiarity were refitted.
- **By the pre-registered rule this is not a promotion** (82.66 < 82.75). It was
  deployed anyway because round 9's checkpoint cannot load into the new reader,
  and the alternative was to revert the reader the user asked for. The cost is
  0.09 validation points. Round 9 is kept as `checkpoints/v2b_round9.pt` +
  `v2b_memory_round9.npz` + `v2b_cortex_best_round9.pt`; it runs only with the
  code before this change (commit 239de79).
- r10rag: with the comparator, memory took back less of round 10's never-trained
  gain (cortex 77.9 -> final 76.2; with global trust 77.8 -> 74.7), but its
  trained tests stay lower. That is why round 11 retries the zero-shot loss.
- Sounds: memory alone is weaker than cortex (ESC-50 84.2 vs 89.5) and CA1 gives
  it 0.20-0.56 on the sound tests. A test pig grunt that cortex and memory both
  named "pig" got w = 0.06 and a HOLD.

The dashboard keeps its committed palette and layout (239de79): all 8 original
tabs (ROUTING, NETWORKS, ACTIVITY, WEIGHTS, MEMORY, RAG, OVERLAY, GUIDE) and the
SYSTEM panel with CPU and RAM. On 2026-12-23 the user asked for a ninth, BRAIN 3D
(`brain3d.py`), and a cleaner finish in the same colours. A four-view redesign (Overview, Region, Memory,
Weights) was tried on 2026-12-12 and rejected by the user; don't bring it back.
Every tab was then wired to this backend: the old trust gave way to the
comparator's memory share *w* (RAG's GATES box, MEMORY's FINAL line, the
hippocampus columns in NETWORKS and ACTIVITY), the store is drawn in 8 labelled
groups, and recalled pictures are read on the worker thread (ImageNet parquet
reads on the UI thread had stalled every redraw). `python -m v2b.dashboard
--model TAG` opens a tagged candidate, titled CANDIDATE.

BRAIN 3D is a view only: the same numbers as ROUTING, on a brain. The first
shape was generated and the user said it looked wrong, so since 2026-12-24 it is
fsaverage5, a surface averaged from 40 people's MRI, taken from the nilearn 0.14.1
wheel (its own note lists the surface's licence as "unknown", so check before
redistributing it). `python -m v2b.brain_surface` builds `data/brain_surface/`
once. Lobes are grown from named gyri with sulci expensive to cross, so borders are
approximate. Parts with no network (postcentral gyrus, cingulate, callosum,
cerebellum, brainstem) stay grey.
It has two modes. "lines" stands each region's own network inside a wire brain
(`circuits.py`): dots are real units, lines real weights, light what each unit did
on this input. Hooks record it and change nothing; the self-test compares the
answer with and without them.
Until 2026-12-25 the light looped every 5 s on hand-set times, always showing
the final pass, on the near hemisphere only ("half a brain", the user said). Now it
is the last percept replayed over 8 s along ROUTING's graph: each region lights on
both hemispheres when the signal reaches it, on each pass with that pass's own
activity, and a silent sense stays dark. A picture and a sound together light all
14 networks. `circuits.Probe` also times every region, so lobes flash live while the
model computes and the caption gives real milliseconds. The replay is NOT execution
order: the program runs the lobes one after another and applies the relays' gains
afterwards, and the module's docstring says so.
Drawing is on the CPU. Both hemispheres first took it to about 100 ms a frame, half
of it Windows handing out fresh memory at ~6 ms a buffer; buffers are now reused:
54 ms a frame dragged in lines, 39 ms in surface. Spin goes by the clock, 45 degrees
a second (it was 0.7 a frame, about 10), at 19 frames a second in lines and 26 in
surface. A negative "time since the signal" once drew discs 900,000 px wide and took
7 s a frame inside a region; the self-test now checks for it. It needs numba;
without it the tab says so and the other eight work.
`v2b/BRAIN.md` explains AI, language models and the brain to a newcomer, and maps
each network to its region.
Fixed on the way: ROUTING drew the dorsal stream lit for a sound, while NETWORKS
showed it silent.

### v2.B round 11 -- NOT deployed (2026-12-11)

Round 10's zero-shot loss (`ZERO_SHOT_KEEP = 1.0`, T 2) on EVERY frontal pass,
weighted like the main loss, with CA1's comparator reading memory. 113 min of
cortex. Kept as `checkpoints/v2b_r11.pt` + `v2b_memory_r11.npz` +
`v2b_cortex_best_r11.pt`; record `results/v2b_train_r11.json`. Try it with
`python -m v2b.dashboard --model r11`. `ZERO_SHOT_KEEP` is back to 0.

| | r9rag (deployed) | round 11 |
|---|---|---|
| pooled validation (final) | **82.67** | 82.39 |
| CIFAR-100 | 91.4 | 91.1 |
| Tiny-ImageNet | 88.5 | 87.7 |
| ImageNet photos | 86.5 | 86.2 |
| ImageNet-R | 94.6 | 93.4 |
| ImageNet-Sketch | 75.4 | 74.9 |
| ESC-50 | 89.2 | 87.2 |
| AudioSet | 35.8 | 35.6 |
| FSD50K | 65.7 | 65.6 |
| never-trained, cortex | 75.9 | **78.5** (untrained 79.5) |
| never-trained, final | 75.9 | **77.5** |
| memory's share, validation / class hidden | 0.62 / 0.04 | 0.68 / 0.07 |

What it showed:
- Holding every pass fixed round 10's split loop (CIFAR by pass, cautious keep:
  round 10 91.0, 91.1, 85.4; round 11 83.1, 87.5, 88.4). The loop now improves
  pass by pass, but no pass reaches round 9's.
- Never-trained is the best any round has scored after training (77.5 final,
  1.6 points above deployed, 2.0 below untrained), and memory took back only 1.0
  of the cortex's gain (round 10 with global trust: 3.1).
- It costs every trained test 0.1-2.0 points (ESC-50 most), and pooled
  validation, the selection rule, falls 0.28. So the trade is the same as round
  10, only smaller: what holds never-trained names near zero-shot also holds
  trained names back. Not deployed by the rule. Choosing it would mean valuing
  never-trained classes over the trained tests -- the user's call.

### v2.B weight average of round 9 + round 11 -- NOT deployed (2026-12-11)

Both cortices start from the same seed and stay close (median cosine of their
weights 0.82), so their average ("model soup", equal weights fixed beforehand)
was refitted: `--refit --from soup --tag soup`, 55 min. Pooled validation 82.29
vs deployed 82.67 -> not deployed. The averaged cortex alone scored 81.31 on
validation, below both parents (round 9 82.65, round 11 81.62): there is a loss
barrier between them, so averaging does not work here. Tests: CIFAR 90.5,
Tiny 88.0, ImageNet photos 86.7, ImageNet-R 94.5, Sketch 76.0, ESC-50 87.0,
AudioSet 36.3, FSD50K 65.5, never-trained 77.5. Kept as `checkpoints/*_soup*`.

### v2.B round 12: 136,168 new training items -- NOT deployed (2026-12-24)

34,337 ImageNet photos, 27,427 sketches and 74,404 AudioSet clips on top of
round 9's data and recipe, after dropping 4,718 near-copies of validation and
test items. 137 min of cortex; the store grew from 339,364 to 475,532 memories.
Kept as `checkpoints/v2b_r12.pt` + `v2b_memory_r12.npz` +
`v2b_cortex_best_r12.pt`; record `results/v2b_train_r12.json`. Try it with
`python -m v2b.dashboard --model r12`. `TRAIN_ON_ROUND12` is back to False;
set it True to refit it.

| | r9rag (deployed) | round 12 |
|---|---|---|
| pooled validation (final) | 82.67 | 82.73 |
| CIFAR-100 | **91.4** | 91.0 |
| Tiny-ImageNet | **88.5** | 88.0 |
| ImageNet photos | 86.5 | **87.0** |
| ImageNet-R | **94.6** | 93.7 |
| ImageNet-Sketch | 75.4 | **78.1** |
| ESC-50 | 89.2 | 90.0 |
| AudioSet | **35.8** | 34.0 |
| FSD50K | 65.7 | **66.7** |
| never-trained, cortex | **75.9** | 73.8 (untrained 79.5) |
| never-trained, final | **75.9** | 73.7 |
| memory's share, validation / class hidden | 0.62 / 0.04 | 0.61 / 0.05 |

What it showed:
- A tie. The validation lead is 0.06 points, 14 of 24,092 items, and four tests
  rose while four fell. Read literally the rule would pick round 12; a lead that
  small is no evidence, and never-trained classes, the open regression, fell 2.2.
  So it was not promoted. Switching is the user's call.
- Sketches are the one clear gain (+2.7), and the one source where the new data
  more than tripled the old (10,748 -> 38,175).
- 74,404 clips aimed at the names with the fewest did not help AudioSet, the test
  they came from (-1.8). ESC-50's +0.8 is 3 clips of 400.

Where training stands: round 9 (82.75 with the old reader), r12 82.73, r9rag
82.67, r10rag 82.59, round 11 82.39, soup 82.29. Six candidates within 0.5
points, the last with 40% more data, so neither more rounds nor more of the same
data is expected to pay. The next real step needs a new lever: memory keyed on a
representation other than the cortex's own (memory alone is 81.6 and agrees with
cortex on most inputs, which is why mixing them adds little).
