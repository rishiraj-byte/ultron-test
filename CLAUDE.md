# brain-ai

A brain-inspired AI in four builds. **Read `STATE.md` before doing anything** — it
carries the verified numbers, which checkpoint to trust, and the traps that have
already cost hours. This file is the short version that loads automatically.

## What is here

| | v1 | v2 | v3 |
|---|---|---|---|
| Run it | `python desktop_app.py` | `python desktop_app_v2.py` | `python -m v3.dashboard` |
| Signals | float vectors | float vectors | binary spikes |
| Learning | backprop | backprop | local plasticity only |
| Status | superseded | **trained, working** | runs, does not learn |
| Checks | 82 | 115 | 27 |

**v2 is the deliverable.** Image 59.3% (chance 1%), text 66.0% (chance 5%). It takes
text, image, audio, video and sensor; all 9 input combinations are verified.

**v3 is a clean fork under `v3/`** that imports nothing from v1 or v2 and modifies
nothing outside its own directory. Keep it that way.

**v2.B is a fourth build under `v2b/`**, self-contained on the same terms. Frozen
open-weight networks placed by anatomy (SigLIP 2 So400m vision split occipital /
ventral stream, Depth Anything V2 Small as parietal, LAION CLAP as temporal with
an arcuate path to frontal, SigLIP 2 text as frontal with 1,629 names), a 3.30M
trained circuit, a hippocampus whose CA1 comparator sets memory's share of each
answer (RAG), an amygdala that gates motor (GO / HOLD + confidence), no language
model. Image, audio and video only -- no text input. Deployed: round 9's cortex
with the comparator (`r9rag`, 2026-12-11; round 9's own files, kept as
`*_round9`, need the code before that change). Trained on
281,155 pictures (CIFAR-100, Tiny-ImageNet, 782 ImageNet classes as 144 photos
each, ImageNet-R art/toys, ImageNet-Sketch) and 58,209 sounds (ESC-50, AudioSet,
FSD50K; VGGSound is encoded but off -- it hurt every sound test), with label
smoothing + feature dropout. Test: CIFAR-100 91.4%, Tiny-ImageNet 88.5%,
ImageNet photos 86.5%, ImageNet-R 94.6%, Sketch 75.4%, ESC-50 89.2%, AudioSet
35.8%, FSD50K 65.7%; never-trained classes 75.9% (untrained 79.5% -- the open
regression). Memory gets 62% of the answer on validation, 4% when the class is
missing from the store. Round 12 (`--model r12`, 40% more data) tied it on
validation and lost 2.2 points on never-trained classes, so it is not deployed.
Train with `--tag NAME` so a
run never overwrites the deployed model; `dashboard --model NAME` opens it. `python -m v2b.train --watch` shows training live; `--refit`
redoes everything after the cortex. Checks: `python -m v2b.verify_v2b` (43).
See `v2b/README.md`.

## Before you change anything

Run the checks. They take a few minutes and they are the whole point of the project:

```bash
python status.py            # is v2 trained; what can this machine decode
python verify_v2.py         # 115 checks
python -m v3.verify_v3      # 27 checks
```

## Standing rules

- `LATENT_DIM` lives in `config.py` only. Never hardcode it. Same for every other
  constant — if a number matters, it belongs in a config file.
- Every white-matter connection is a named `Tract` object with its own conduction
  delay. Never an anonymous tensor add. Lesion experiments depend on this.
- Basal ganglia output goes to the **thalamus**, never to the output.
- Encoders stay un-pooled: ResNet keeps its 7x7 grid, MiniLM stays token-level,
  Whisper stays frame-level.
- All pretrained backbones frozen. Note that `requires_grad = False` does **not**
  freeze BatchNorm buffers — that bug cost 46 accuracy points and was invisible in
  the loss curve.
- v3 contains no gradient anywhere. No loss, no optimiser, no `.backward()`. A gate
  scans the source for those tokens.
- Report gradient coverage **and** ablation delta per module. Coverage alone is not
  enough: frontal cortex receives gradient on every batch, displaces cortical state
  more than any other module when cut (142.1%), and contributes **nothing** to
  accuracy. See `STATE.md`.

## Working on this machine

- **`ps aux` in Git Bash cannot see Windows processes.** It reports nothing for a
  running `python.exe`. Use PowerShell:
  `Get-CimInstance Win32_Process -Filter "Name like 'python%'"`
- **Do not run GPU work while training.** 6 GB card, and the user's own dashboard
  takes ~3.7 GB of it.
- Training runs take hours. Launch them in the background and do not poll.

## Style

Comments explain **why**, and where a decision was forced by a measurement, they
quote the measurement. That convention is the project's actual documentation —
follow it rather than describing what the code already says.

Report findings straight, including the unflattering ones. Two of this project's
three real results are negative.
