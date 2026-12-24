# v2.B

A brain-inspired perception system with no language model. It looks at a picture, listens to a sound, or watches a video, and says what it is, or says "not sure". Pretrained, open-weight networks sit where the anatomy puts them. Between them is a small circuit v2.B trained itself, a hippocampus that does retrieval-augmented recognition, and an amygdala that decides whether to answer. It lives entirely in `v2b/`, imports nothing from v1, v2 or v3, and changes nothing outside this folder.

```
image / sound / video (-> 8 frames + soundtrack)
  THALAMUS  [ pulvinar . LGN . MGN ]  tiny gates; frontal can turn each up or down (TRN)
  OCCIPITAL      SigLIP 2 So400m vision, blocks 1-13    V1 -> V4
  VENTRAL STREAM SigLIP 2 So400m vision, blocks 14-27   V4 -> IT: WHAT (temporal lobe)
  PARIETAL       Depth Anything V2 Small                depth, surface slope
  DORSAL STREAM  V4 grid + parietal, per place          WHERE                       trained
  TEMPORAL       LAION CLAP (auditory cortex)           hears; its sound LEXICON
                   names the sound -> ARCUATE FASCICULUS -> frontal
  STS            sight (ventral) meets sound (temporal)                              trained
  POT            fuses dorsal + STS  <-- 3 passes -->  FRONTAL (SigLIP 2 text,       trained
                                                        1,629 names)
  HIPPOCAMPUS    entorhinal keys -> the store (339,364 keys) -> CA1 vote;          trained
                 CA1's comparator sets memory's share of the answer;
                 + episodes you taught it
  AMYGDALA       hears cortex AND the hippocampus -> GO / HOLD + confidence          trained
  MOTOR          GO: the answer.  HOLD: "not sure -- maybe X".
```

| Network | Where | Weights | Licence |
|---|---|---|---|
| `google/siglip2-so400m-patch14-224`, vision | occipital (blocks 1-13) + ventral stream (14-27) | 428M | Apache-2.0 |
| `google/siglip2-so400m-patch14-224`, text | frontal (names every picture and sound) | 708M | Apache-2.0 |
| `depth-anything/Depth-Anything-V2-Small-hf` | parietal | 25M | Apache-2.0 |
| `laion/larger_clap_general`, audio | temporal (auditory cortex) | 69M | Apache-2.0 |
| `laion/larger_clap_general`, text | temporal's sound lexicon (built once) | not counted | Apache-2.0 |

That's 1.23 billion frozen weights. v2.B trains 3.30 million of its own:
- cortex: 3.00M
- memory readout: 0.30M
- amygdala: 289

**Vocabulary: 1,629 names** that frontal can answer with:
- CIFAR-100's 100 classes plus ImageNet's 1,000 (including "web site" and "monitor"): 1,075 picture names;
- ESC-50's 50 sounds plus AudioSet's 527: 554 sound names.

v2.B trains on about 1,560 of these names: ~1,070 picture names (CIFAR-100, Tiny-ImageNet, and 782 ImageNet classes as real photos, plus art, cartoons, toys and pencil sketches of them) and ~490 sound names (ESC-50, AudioSet, FSD50K). It recognises the rest zero-shot.

**Deployed: round 9's cortex with CA1's comparator** (2026-12-11; the cortex is from 2026-11-02). 281,155 training pictures, 58,209 training sounds, 8 epochs. Every round, and why each one was or was not deployed, is in `../STATE.md`.

## Commands

```
python -m v2b.dashboard                  # the console (--model TAG: a tagged candidate)
python -m v2b.verify_v2b                 # 43 checks
python -m v2b.diagnose                   # what it gets wrong on every test, and why
python -m v2b.train --watch              # encode (cached; hours the first time) + train (~2.5 h), in a live window
python -m v2b.train --refit              # keep the trained cortex; redo memory, expertise, amygdala (~20 min)
python -m v2b.monitor                    # the live window on its own; it follows any run in progress
python -m v2b.train --cut "temporal->frontal"   # retrain WITHOUT a part, to measure it
python -m v2b.lessons 1..7               # learn it by poking it -- see LEARN.md
```

It needs `pyarrow` for Tiny-ImageNet, ImageNet, AudioSet, FSD50K and Imagenette (`pip install pyarrow`), and `numba` for the dashboard's BRAIN 3D tab (`pip install numba`). That tab's brain surface is built once with `python -m v2b.brain_surface` (needs `scipy`; downloads 11.5 MB). The ImageNet photos are fetched once with `python -c "from v2b import data; data.fetch_imagenet()"`.

**New here? [BRAIN.md](BRAIN.md)** explains how AI, language models and a brain work, and which network stands in for which part of the brain.

## Watching it train

`--watch` opens a window that follows the run as it happens. The trainer writes each event to `results/v2b_live.jsonl` and the window reads that file, so it can be closed and reopened (`python -m v2b.monitor`) without touching the run.

It shows:
- the stage, time elapsed and time left;
- progress bars while the frozen networks encode the data;
- the loss, every 5 steps;
- validation accuracy after every epoch: pictures, sounds, and never-trained classes;
- 8 pictures from the batch it is learning on, with its guess (green if right, red if wrong);
- speed, learning rate and GPU memory.

## The dashboard

![The BRAIN 3D tab in lines mode, seeing and hearing a train](shots/brain_lines.png)

*Lines mode on a picture and a sound of a train, both from the test sets. Dots are real units, as bright as they fired on this input; inside a region, lines are real weights.*

| Inside the ventral stream | Surface mode |
|---|---|
| ![Seven layers of the ventral stream](shots/brain_inside_ventral.png) | ![The same percept on the surface](shots/brain_surface.png) |


One window with nine tabs. **FOCUS** (or a click on the graph) picks the region the other tabs look at. **Double-click** a region on the graph to open it up: its ACTIVITY (blocks, attention, which neurons fired), or RAG for the hippocampus and amygdala. The panel on the right is always there: **SYSTEM** (CPU, RAM, GPU memory, memories stored), the **ANSWER** and the amygdala's GO / HOLD, **cortex / memory / final** with CA1's memory share and familiarity, and the thalamic gains. Under it all, **OUTPUT**: what motor said, and GOOD / BAD / "no, it's a:" to tell it whether it was right.

| Tab | What it shows |
|---|---|
| ROUTING | The graph, each arrow lit by what it carried on each of the 3 passes (replay them from the left). It includes the THALAMUS box around its relays, the Ventral and Dorsal stream boxes, the **arcuate** line from temporal to frontal, the RAG DATABASE under the hippocampus, its familiarity, and the amygdala's GO/HOLD verdict to motor. A cut connection is red |
| BRAIN 3D | the same graph where it sits in a real brain: 15 lobes, streams, relays and deep parts, coloured by kind (cyan frozen, orange trained, green memory) and lit by this percept, with the 22 connections (and the three input fibres) as fibres. The light is the last percept replayed over 8 seconds: a region glows, on both hemispheres, when the signal reaches it along ROUTING's graph, on each of the 3 passes with that pass's own activity. A missing sense or a cut connection stays dark; load a picture and a sound together to light every lobe. The caption names the region and how long it really took. While the model is computing, lobes flash as each one really runs. Drag to turn, wheel to zoom, click to focus, double-click to open a region up. Buttons give left, right, front, back, top and a **cut-through**; **streams**, **labels**, **spin** and glass / clear / solid can be switched; **spin** makes a turn in 8 seconds. Grey parts have no network in v2.B. The shape is fsaverage5, a real surface averaged from 40 people's MRI; the lobe borders on it are approximate. **lines** is a second mode: the brain as a wire mesh with each region's own network standing inside it. Every dot is a real unit, nearly every line a real weight (amber +, blue −; a memory's line to its name is how strongly it was recalled), and units light up by what they did on this input. Click a region to fly into its network, click empty space to fly out. Up to 26 units per layer are drawn (half the most active, half spread evenly) and the strongest and busiest weights between them. It is a view: it changes nothing in the model. Needs `numba` |
| NETWORKS | every region as columns of circles: each lobe block by block (occipital, ventral, parietal, temporal), and the hippocampus as entorhinal key → recalled → memory vote → CA1 comparator → memory share |
| ACTIVITY | per-block activation maps, attention maps, and which neurons fired in every block. For the hippocampus: the recalled memories, the comparator's inputs and the memory share it set |
| WEIGHTS | every weight tensor, as a heatmap, histogram and statistics. **x live input** shows which connections carried signal; **zero it** / **restore** edit weights live |
| MEMORY | FINAL = (1 - w) x cortex + w x memory, name by name; CA1's familiarity; the amygdala's verdict; your episodes; the 32 recalled pictures, each with a green bar for its share of CA1's vote |
| RAG | the hippocampus as a network, every state and gate live: POT vector → entorhinal key → the store's 32 most active units → CA1's vote → GATES (familiarity, and the memory share *w* the CA1 comparator gave this input) → frontal's ledger, name by name (cortex %, memory %, final %) → the amygdala's 8 inputs, 32 hidden units and value → the GO/HOLD gate → motor. Below it, **the whole store as one layer**: all 339,364 memories, one cell each, in 8 labelled groups by source, lit by how strongly this percept activates them, with the 32 recalled ringed and the groups that hold them lit. Hover any cell to see which memory it is, its picture, its rank and its share of the vote |
| OVERLAY | where POT looked on each pass, IT's attention, the depth map, and frontal's top guesses pass by pass |
| GUIDE | for each region: what it does in a brain, what v2.B uses, where the two differ, and its live numbers |

`--model TAG` opens a model a training run tagged (`train --tag TAG`) instead of the deployed one, to compare them on the same inputs; the title then says CANDIDATE. **lesions...** opens the list of connections to cut.

## Measured (test sets no stage ever saw)

| | untrained | cortex | memory alone | **final** |
|---|---|---|---|---|
| images, CIFAR-100 (10,000; chance 1%) | 37.4% | 91.3% | 91.1% | **91.4%** |
| images, Tiny-ImageNet (10,000; 200 classes) | 56.8% | 88.4% | 87.9% | **88.5%** |
| images, **ImageNet photos** (7,820; 782 classes) | 69.7% | 86.2% | 86.6% | **86.5%** |
| images, **ImageNet-R**: art, cartoons, toys, origami (6,041; 198 classes) | 68.6% | 94.5% | 94.0% | **94.6%** |
| images, **ImageNet-Sketch**: pencil drawings (2,829; 918 classes) | 61.4% | 74.9% | 75.1% | **75.4%** |
| sounds, ESC-50 fold 5 (400; 50 classes) | 47.2% | 89.5% | 84.2% | **89.2%** |
| sounds, **AudioSet eval** (4,000; 429 names) | 20.1% | 35.2% | 32.3% | **35.8%** |
| sounds, **FSD50K eval** (4,000; 167 names) | 39.2% | 65.6% | 60.3% | **65.7%** |
| never-trained classes, Imagenette (2,000; 10 classes) -- a development set now | 79.5% | 75.9% | | **75.9%** |

Every row is scored against all 1,629 names, by the exact name.
- "cortex" is the cortex as it answered, with expertise (below). At the cautious strength alone (0.30), CIFAR's cortex scores 89.1%.
- The untrained CIFAR figure is low because an exact CIFAR name must beat ImageNet near-synonyms ("bear" vs "brown bear").
- AudioSet's eval is hard by nature: 429 names, each clip given ONE of its several labels, and many labels are broad ("music", "vehicle").
- Imagenette has guided design choices (memory's familiarity gate, expertise), and its classes now have trained neighbours, so it is no longer a clean test.
- Per pass of the frontal loop, CIFAR (cautious strength): 87.7%, 89.2%, 89.1%.
- ImageNet-R and ImageNet-Sketch test pictures are kept apart from their training pictures by a hash split, and every test picture within 0.93 cosine of a training picture (mirror images included) is dropped.

**How it got here** (each column measured on the same tests):

| | 2026-09-29: CIFAR + Tiny | + ImageNet photos, 12 epochs, expertise | + 45k sounds | + 8 photos/class, 12k rare sounds, 16 epochs | **+ label smoothing, feature dropout (now)** |
|---|---|---|---|---|---|
| pooled validation | -- | 77.2% | 81.6% | 81.8% | **82.3%** |
| CIFAR-100 | 90.7% | 90.2% | 90.8% | 90.5% | **91.2%** |
| Tiny-ImageNet | 88.3% | 87.3% | 87.5% | 87.8% | **87.9%** |
| ImageNet photos, 782 classes | not trained on (untrained 69.7%) | 83.5% | 83.5% | 84.1% | **84.4%** |
| ESC-50 sounds | 96.2% | 95.2% | 88.2% | 87.0% | **87.5%** |
| AudioSet eval | -- | 14.7% | 34.8% | 33.4% | **35.2%** |
| FSD50K eval | -- | 36.9% | 63.4% | 65.6% | **65.8%** |
| Never-trained (dev) | 74.9% | 81.9% | 81.1% | 79.0% | 77.4% |

That was round 6. Rounds 7-9 (round 6's column repeated; round 7 was not deployed):

| | round 6 | round 7: + 88 photos/class, art + sketches, VGGSound | round 8: same, without VGGSound | **round 9: same, 8 epochs (now)** |
|---|---|---|---|---|
| pooled validation | 82.3% | 82.1% | 82.4% | **82.8%** |
| CIFAR-100 | 91.2% | 90.8% | 90.7% | **91.4%** |
| Tiny-ImageNet | 87.9% | 87.8% | 88.0% | **88.4%** |
| ImageNet photos | 84.4% | 86.1% | 86.2% | **86.4%** |
| ImageNet-R (art, toys) | 78.2% (cortex) | 94.2% | 93.9% | **94.7%** |
| ImageNet-Sketch | 68.1% (cortex) | 75.5% | 75.3% | **75.5%** |
| ESC-50 sounds | 87.5% | 86.8% | 89.5% | **89.5%** |
| AudioSet eval | 35.2% | 34.6% | 34.3% | **35.9%** |
| FSD50K eval | 65.8% | 64.0% | 65.1% | **65.9%** |
| Never-trained (dev) | 77.4% | 74.4% | 75.1% | 73.3% |

**The amygdala.**

| | images | sounds (ESC-50) |
|---|---|---|
| lets through (GO) | 94%, of which 94.3% are right | 81%, of which 95.7% are right |
| holds back (HOLD) | 6%, of which only 41.4% would have been right | 19%, of which 62.3% would have been right |

With no thalamic drive (for example, the ears' gate forced shut), it says HOLD instead of naming something.

**Memory (RAG).** The store holds a key for every training example: 339,364 (281,155 pictures, 58,209 sounds). For each input, CA1's comparator sets memory's share of the answer: on validation it averages **0.62**, and **0.04** when the true class is hidden from the store. Per test: CIFAR 0.74, Tiny 0.69, ImageNet photos 0.57, ImageNet-R 0.62, sketches 0.46, ESC-50 0.56, FSD50K 0.39, AudioSet 0.20, and 0.07 on the never-trained classes. It replaced one global trust (0.128), which left the answer below memory alone on ImageNet photos (86.1% vs 86.5% in round 10). Accuracy on the trained tests moved by at most 0.3 points: where memory is right, cortex mostly is too. What changed is that memory no longer drags things it has never seen. See finding 17.

## Findings, including the unflattering ones

1. **Training on 150 names wrecked the other 1,479.** At full strength, POT's learned correction pulled never-trained pictures toward trained names, and accuracy on them fell from 79.5% to 33.4% (29.5% when trained on CIFAR alone).
   - Scaling the correction showed it was the right direction but far too strong.
   - v2.B keeps **0.40** of it. That was chosen on the *validation* sets alone: the weakest strength within 3 points of full strength on CIFAR and ESC-50 validation.
   - On validation pictures, 0.40 scores 87.5% against 88.6% at full strength.
   - Result: never-trained classes 79.3% from cortex, against 79.5% zero-shot.
   - This is WiSE-FT-style blending with the zero-shot model (Wortsman et al. 2022).
2. **Memory dragged novel things toward what it knew.** It stores only the classes it trained on, so for a church it recalled castles and voted for them just as confidently as for a familiar input. In the CIFAR-only build, never-trained accuracy fell 76.5% → 67.8%.
   - Fix: CA1 now gates its vote by **familiarity**, meaning how close the nearest memory really is.
   - The gate half-opens at 0.65 similarity. That threshold comes from validation data.
   - With the gate, the fall was 3.1 points (76.5% → 73.4%) in the CIFAR-only build. With 136,200 memories it is 4.4 (79.3% → 74.9%). A bigger store costs the never-trained classes more.
   - The remaining fall was deliberately left, because tuning it away on the test set would make the test meaningless.
3. **Sound needs its own lexicon.** A linear "bridge" from CLAP's space into frontal's, fitted on text pairs, named ESC-50 test sounds 17.5% right; CLAP in its own space got 89.8%. Even inside CLAP, sounds and words don't sit in quite the same place (the "modality gap").
   - So the temporal lobe keeps its own sound vocabulary (Wernicke's area) and sends its scores to frontal over the arcuate fasciculus.
   - Cutting that path after training costs 53.3 points on sounds.
4. **The pretrained networks still do most of the work,** and the feedback loops earn little here.
   - Cutting frontal→POT after training costs 1.1 points. Cutting frontal→thalamus *raises* accuracy by 1.5.
   - When measured on the previous networks by retraining without each, they were within noise.
   - Depth earns more: cutting pulvinar→parietal or parietal→dorsal costs 6.3 points, and dorsal→POT 3.9.
5. **Trained on CIFAR alone, v2.B was worse than no training at all on 200 ImageNet classes, and no test showed it.**
   - This was measured by retraining the old recipe (25,000 CIFAR pictures) on the same networks. It reproduced the old build: CIFAR 90.5%, sounds 95.0%, never-trained classes 73.8%.
   - On Tiny-ImageNet's test it scored **33.0%**. Zero-shot scores 56.8%.
   - 83% of its wrong answers were one of CIFAR's 100 names: monarch → "butterfly", school bus → "bus", bullet train → "train", black widow → "spider". It still recognised the kind of thing, but lost ImageNet's finer name. Zero-shot, only 18% of wrong answers are CIFAR names.
   - Memory made it worse (38.6% → 33.0%). Its store held only CIFAR classes, and the familiarity gate, set on CIFAR, did not see these pictures as unfamiliar. Their nearest memory sat at 0.648 similarity, just past the gate's 0.635, so memory voted on 55% of them.
   - The 10-class never-trained test only moved 79.5% → 76.5%. Its classes (church, parachute, golf ball) have no CIFAR near-name to collapse onto.
   - **What the extra data bought** (135,000 pictures against 25,000):

     | | CIFAR-only | now |
     |---|---|---|
     | Tiny-ImageNet | 33.0% | **88.3%** |
     | CIFAR-100 | 90.5% | 90.7% |
     | sounds | 95.0% | 96.2% (5 more clips of 400) |
     | never-trained classes | 73.8% | 74.9% |

   - Almost all of the gain is in the 200 classes it now trains on. On CIFAR it bought 0.2 points.
   - Retrain-without numbers for the current networks weren't rerun. The older ones are kept in `results/v2b_train_without_*.json`.

6. **More classes cost a little on the old benchmarks.** Training on 782 more ImageNet classes (real 256 px photos, 48 per class) took Tiny-ImageNet from 88.3% to 86.9% and CIFAR from 90.7% to 90.3%, while the new classes went from untrained 69.7% to 83.5%. More trained neighbours make fine distinctions harder.
7. **The cautious correction became too cautious, so expertise was added.** The 0.40/0.30 rule protects names never trained on; with ~1,070 of 1,075 picture names trained it cost ~3 validation points on all of them (0.30 -> 85.0%, 0.60 -> 88.0%).
   - Now the cautious strength answers first; an answer the hippocampus holds memories of is re-read at a stronger strength (0.75), chosen on validation. Cut `hippocampus->POT` and it is off.
   - A strong correction for EVERY answer scored higher on validation but cost never-trained classes 2.8 points; expertise cost them nothing.
   - Side effect: memory's fitted trust fell from 0.21 to 0.03. The cortex now does nearly all the work, and RAG's contribution to accuracy is about zero. (The global trust has since been replaced by a per-input comparator: finding 17.)
8. **Sounds: 10 times the names, 7 points lost on ESC-50.** 45,000 clips from AudioSet and FSD50K (one name per clip, AudioSet words mapped onto ESC-50's where they are the same sound) took AudioSet eval from 14.7% to 34.8% and FSD50K eval from 36.9% to 63.4%, and pictures gained 0.5 on validation. ESC-50 fell from 95.2% to 88.2%.
   - The errors are overlapping names, not deafness: crickets -> "insects", pouring water -> "liquid", chirping birds -> "bird vocalization", pig -> "livestock", and washing machine -> "engine" (no new washing-machine clips; hundreds of engines).
   - Logit adjustment for class frequency (Menon et al. 2021) did not fix it: on validation it traded ESC-50 (+2) for the new sounds (-3).
   - Chosen on validation anyway: pooled 81.6% vs 77.2%, and with each sound set weighted equally 68.4% vs 61.5%. The previous model (`checkpoints/v2b_expertise.pt`) was kept for a while for anyone who only needed ESC-50's 50 sounds; it was removed in the 2026-10-26 cleanup.
9. **Leaks found and closed before they counted.** 229 FSD50K clips are cut from the same freesound recordings as ESC-50's validation/test clips (removed by ID), 29 more were near-copies by CLAP similarity (removed), and FSD50K's val/test held recordings ESC-50's training clips came from (removed). ImageNet "twins" of held-out classes (tape player for cassette player, tiger cat for tabby, ...) and ImageNet's computer "mouse" (which the vocabulary filed under the rodent) are not trained on.
10. **More data has stopped paying much.** Round 5 added the next 8 photos of each ImageNet class (48 -> 56), 12,122 rare-sound clips from AudioSet's unbalanced set, and 16 epochs. Pooled validation rose only 81.6% -> 81.8% (pictures tied, sounds slightly up), so it was deployed by the rule, but the tests go both ways: ImageNet photos +0.6, FSD50K +2.2, Tiny +0.3, against CIFAR -0.3, ESC-50 -1.2, AudioSet -1.4, never-trained -2.1. The best epoch was 5 of 16: training past it only memorised. The frozen networks set the ceiling; disk (D: has ~1.8 GB free) limits further data.
11. **Regularisation beat more data.** Round 5 kept epoch 5 of 16: past it the model memorised the cached features, which are identical every epoch. Round 6 added label smoothing (0.1) and dropped 10% of each input grid during training. It kept improving to epoch 16, and pooled validation rose 81.8% -> 82.3%, the largest gain of the last three rounds. Every test improved except the never-trained development set (79.0% -> 77.4%).
12. **A taught memory fired for the whole class, and the checks caught it.** A taught episode fired when an input was 0.80 similar to it. Label smoothing pulls a class together: two different same-class validation pictures cleared 0.80 21% of the time with round 5's cortex and 72% with round 6's (median 0.70 -> 0.88). Teaching one bear "garden gnome" renamed another bear. The bar is now measured per trained model as the 99.5th percentile of same-class, different-item similarity on validation (0.975 for this model), so only the same input or a near-copy matches.
13. **Drawings were the gap, and training on them closed it.** Round 7 added 22,924 ImageNet-R pictures (art, cartoons, origami, toys, sculpture) and 10,748 ImageNet-Sketch drawings, plus 88 more photos per ImageNet class. ImageNet-R went 78.2% -> 94.2% and sketches 68.1% -> 75.5%. Pooled validation still fell slightly (82.3% -> 82.1%), because round 7 also added VGGSound, so round 7 was not deployed.
14. **More sound data made every sound test worse.** VGGSound (11,049 YouTube clips mapped onto 185 of our names) took validation sounds 54.6% -> 53.1%, ESC-50 87.5% -> 86.8%, AudioSet 35.2% -> 34.6% and FSD50K 65.8% -> 64.0%. Round 8 is round 7 without it, and ESC-50 rose to 89.5%. More data is not automatically better; this was the second time it was measured (finding 10).
15. **Half the training beat twice the training.** Round 8's curve: pictures flat from epoch 4 (87.5% -> 87.9%), sounds peaking at epoch 6 (54.7%) then falling to 52.3%, never-trained classes falling throughout. Keeping the best epoch (8 of 16) was not enough: under the one-cycle schedule that epoch was taken at a high learning rate, before the rate wound down. Round 9 trains 8 epochs, so the rate finishes decaying where validation peaks. Every test went up and the cortex trained in 110 minutes instead of 240.
16. **The one remaining regression: things it has never been taught.** Imagenette went 79.5% (untrained) -> 77.4% (round 6) -> 74.4% -> 75.1% -> 73.3% (round 9). Every round trades some of the frozen networks' general knowledge for the names it practises. The next fix is a loss that keeps frontal's scores near the untrained ones on names absent from training. Choosing its strength needs an open-vocabulary *validation* split of its own, because Imagenette is the test. That loss was tried twice at a fixed weight (Learning without Forgetting, KL to the untrained scores): round 10 on the last pass, round 11 on every pass. Round 11 reached 77.5% never-trained (cortex alone 78.5%), but lost 0.1-2.0 points on every trained test and 0.28 on pooled validation, so neither was deployed. Both are kept (`--model r11`).
17. **Memory got its say, and it barely changed the score.** A per-input comparator in CA1 gives memory 62% of the answer on validation instead of a flat 12.8%, and drops to 4% when the class is missing from the store. On the trained tests the final answer moved by at most 0.3 points, and it is still not always above the better of cortex and memory (ImageNet photos 86.5% vs memory alone 86.6%; ESC-50 89.2% vs cortex 89.5%). Never-trained classes rose 73.3% -> 75.9%, but most of that came from fewer novel pictures being re-read as "expert", not from memory's vote. Pooled validation was 82.66% vs round 9's 82.75%: by the selection rule this is not an improvement, and it was deployed because round 9's file cannot load into the new reader.
18. **40% more data was a tie.** Round 12 added 34,337 ImageNet photos, 27,427 sketches and 74,404 AudioSet clips. Pooled validation went 82.67% -> 82.73%, which is 14 of 24,092 items. Sketches rose 75.4% -> 78.1%, FSD50K +1.0, ImageNet photos +0.6 and ESC-50 +0.8; AudioSet fell 1.8, ImageNet-R 0.9, Tiny 0.5, CIFAR 0.4, and never-trained classes 2.2 (75.9% -> 73.7%). It is kept (`--model r12`) but not deployed.

## Data

| Data | Use | Licence / notes |
|---|---|---|
| CIFAR-100 | 45,000 train, 5,000 validation, 10,000 test | |
| Tiny-ImageNet | 90,000 train (450 per class), 10,000 validation. Its own 10,000-picture validation set is the **test** | `zh-plus/tiny-imagenet`. ImageNet terms: non-commercial research |
| ImageNet photos | 782 classes not in Tiny or Imagenette: 144 train (48 + 8 + 88 more, splits of their own; the 88 lose 125 photos that sat within 0.97 cosine of a val/test photo) + 6 validation per class (fetched by row group), and 10 per class from ImageNet's own validation photos as the **test**. No photo appears twice (checked by bytes) | `benjamin-paine/imagenet-1k-256x256`. ImageNet terms |
| ImageNet-R | 22,924 train, 6,041 test (198 classes; art, cartoons, origami, toys, sculpture), split by hash; 813 training pictures within 0.93 of a val/test picture dropped | `axiong/imagenet-r` (Hendrycks et al. 2021); research use |
| ImageNet-Sketch | 10,748 train (15 per class, duplicates removed by checksum), 2,829 test (918 classes), split by hash; 713 near-copies dropped | `songweig/imagenet_sketch` (Wang et al. 2019); research use |
| VGGSound | 11,049 clips encoded for round 7; **not trained on** since round 8 (`TRAIN_ON_VGGSOUND = False`, finding 14) | `11hu83/vggsound`; CC-BY 4.0 labels, audio from YouTube |
| ESC-50 | folds 1-3 train, 4 validation, 5 test | CC BY-NC 3.0: non-commercial |
| AudioSet (balanced) | ~16,000 training clips; 2,000 validation and 4,000 test from its eval segments | `danjacobellis/audioset_opus_24kbps_balanced`; labels CC-BY 4.0, audio from YouTube (research use) |
| AudioSet (unbalanced, 2 of 96 files) | 12,122 rare-name training clips (names with < 300 clips; no catch-alls; no YouTube id shared with the balanced/eval lists). The files were deleted after encoding | `danjacobellis/audioset_opus_24kbps` |
| FSD50K | ~29,000 training clips (capped at 600 per name with AudioSet); 2,000 validation; 4,000 of its eval set as a **test** | `philgzl/fsd50k`, CC-BY 4.0 (per-clip CC licences). Every clip from an ESC-50 validation/test recording is removed |
| Imagenette | 2,000 pictures, never trained on; a development set now | `johnowhitaker/imagenette2-320` |

## Files

| File | What it holds |
|---|---|
| `config_v2b.py` | every constant and model name |
| `senses.py` | decoding |
| `lobes.py` | the frozen networks, live recording, the sound lexicon |
| `cortex.py` | thalamus, TRN, dorsal, STS, POT, the loop, the arcuate |
| `memory.py` | entorhinal, CA1 (vote, familiarity), store, episodes, amygdala |
| `wiring.py` | the 22 named, cuttable connections |
| `brain.py` | the assembly and `perceive()` |
| `data.py` | datasets and the 1,629-name vocabulary |
| `train.py` | the training stages |
| `monitor.py` | the live training window |
| `diagnose.py` | error breakdown per test set |
| `ragview.py` | the RAG tab: the memory path and the whole store, drawn |
| `brain3d.py` | the BRAIN 3D tab: its two modes, renderer (CPU only), camera and labels |
| `brain_surface.py` | builds the brain's shape from fsaverage5 and grows the lobes on it from named gyri |
| `circuits.py` | reads each region's real units, weights and activity for the lines mode, with hooks that only watch |
| `verify_v2b.py` | the checks |
| `dashboard.py`, `drawing.py`, `guide.py` | the console |
| `lessons.py`, `LEARN.md` | the teaching material |
| `BRAIN.md` | how AI, language models and a brain work, and what v2.B borrows |

Outside `v2b/`:
- `checkpoints/v2b.pt`: the trained parts of the deployed model (round 9), 13 MB.
- `checkpoints/v2b_memory.npz`: its RAG database, 0.86 GB, rebuilt by `train`.
- `checkpoints/v2b_cortex_best.pt`: the trained cortex with what it was trained on, for `--refit`.
- `checkpoints/v2b_round6.pt`, `_round7`, `_round8` (each with its `v2b_memory_roundN.npz` and `v2b_cortex_best_roundN.pt`): earlier rounds, kept so any one can be put back by renaming.
- `python -m v2b.train --candidate` trains into `*_candidate` files and never touches the deployed model; promote by renaming. `python -m v2b.dashboard --candidate` opens a candidate.
- None of the checkpoints are in git (`.gitignore`): they are rebuilt by `python -m v2b.train`.
- `data/v2b_cache/`: 47 GB, every training and test item already run through the frozen networks (grids stored 8-bit). NOT fully rebuildable: the raw AudioSet, FSD50K and VGGSound audio was deleted once encoded, so ~66,000 encoded clips exist only here.
- `data/imagenet_subset/`: 2.4 GB -- ImageNet photos (train/test/more/more2) and the renditions (imr, sketch), read for display and for re-encoding.
- `results/v2b_live.jsonl`: the last run, event by event, for the live window.
- `v2b/memory/`: what you taught it, gitignored.
