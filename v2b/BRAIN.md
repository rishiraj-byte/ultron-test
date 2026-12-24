# How AI works, how a brain works, and what v2.B borrows

Three short explanations, then a map: which network sits in which part of the brain, what it does there, and what the real part does.

![One real percept travelling through the brain](shots/brain_flow.gif)

*v2.B looking at a train while hearing one. Dots are real units and lines are real weights. The replay is slowed down 27 times.*

---

## 1. How AI works

**A neural network is multiplication, repeated.** An input becomes a list of numbers. A layer multiplies that list by a grid of numbers (its **weights**), adds the results up, and bends them slightly so that layers can build on each other. Many layers in a row make a network.

**Nobody writes the weights. They are learned.** Show the network an example, measure how wrong it was (the **loss**), work out which way each weight should move to be less wrong (the **gradient**), and move them all a little. Repeat millions of times.

- **AI** is the broad goal: machines doing things that seem to need intelligence.
- **Machine learning** is one way there: learn from examples instead of hand-written rules.
- **Neural networks** are one kind of machine learning. **Deep learning** means networks with many layers.

**What comes out is a vector.** A trained network turns a picture into a list of numbers in which similar things sit close together. Most of v2.B works by comparing such lists.

## 2. How a large language model works

An LLM is a neural network with one job: **predict the next piece of text.**

1. Text is split into **tokens** (words or parts of words), and each becomes a vector.
2. Those vectors pass through a stack of **transformer** blocks. In each block, **attention** lets every token look at the earlier ones and take what it needs, and then a layer of neurons processes the result.
3. The last vector is scored against every token the model knows. One is picked, added to the text, and the whole thing runs again.

Trained on a huge amount of text, that one job forces it to pick up grammar, facts and patterns of reasoning. Further training on people's feedback turns a text predictor into an assistant. Its knowledge lives in its weights. Many products also let it look things up first, which is called **RAG** (retrieval-augmented generation).

**v2.B has no LLM in it.** It can't chat. It does share the parts:

| | LLM | v2.B |
|---|---|---|
| Building block | transformer | transformer (its lobes are transformers too) |
| Input | text | pictures, sounds, video |
| Output | the next token, over and over | one name out of 1,629, or "not sure" |
| Looking things up | RAG over documents | RAG over 339,364 stored examples: the hippocampus |
| A separate part that can hold an answer back | not usually | the amygdala's GO / HOLD |

## 3. How a human brain works

About 86 billion neurons, each connected to thousands of others, on roughly 20 watts. A neuron adds up what arrives and, past a threshold, fires a spike. Learning changes the strength of the connections. It happens all the time, mostly by local rules, not by a separate training phase.

The brain is specialised by region, and the wiring between regions is much of the story:

1. **The senses go through the thalamus**, a relay in the middle. The LGN passes on vision and the MGN hearing. The pulvinar helps steer visual attention.
2. **Vision starts at the back**, in the **occipital lobe**: edges first, then textures and shapes.
3. **Then it splits in two.** The **ventral stream** runs into the temporal lobe and works out *what* a thing is. The **dorsal stream** runs up into the **parietal lobe** and works out *where* it is and how to act on it.
4. **Hearing goes to the temporal lobe.** Behind it, in Wernicke's area, sounds meet their meanings. A thick bundle of fibres, the **arcuate fasciculus**, links that area to the frontal lobe.
5. **The streams meet** in the superior temporal sulcus (STS) and around the junction of the temporal, parietal and occipital lobes (POT).
6. **The frontal lobe decides**, and sends its expectation back down, so what you expect changes what you perceive.
7. **The hippocampus remembers.** It stores experiences and recalls a whole one from a part of it.
8. **The amygdala judges.** It tags things as good or bad and can stop you from acting.
9. **The motor cortex acts.**

## 4. What we put where

| Brain part | What it does in a person | What sits there in v2.B | Kind | What it does in v2.B |
|---|---|---|---|---|
| **LGN, pulvinar, MGN** (thalamus) | relay each sense and set its strength | three tiny gate networks | trained by v2.B | one gain per sense, per pass |
| **TRN** (thalamus) | lets the cortex turn relays up or down | one small linear layer | trained by v2.B | frontal's current guess adjusts the gains |
| **Occipital lobe** | edges, textures, shapes | SigLIP 2 vision, blocks 1–13 | frozen transformer (Google) | turns pixels into visual features |
| **Ventral stream** | *what* is it? | SigLIP 2 vision, blocks 14–27 | frozen transformer (Google) | turns features into one identity vector |
| **Parietal lobe** | where, how far | Depth Anything V2 Small | frozen transformer | depth map and surface slope |
| **Dorsal stream** | *where* is it? | small network | trained by v2.B | joins what was seen to where it was |
| **Temporal lobe** | hearing, and the meaning of sounds | LAION CLAP | frozen transformer | hears the sound and names it from its own lexicon |
| **Arcuate fasciculus** | links sound meaning to frontal | a named connection | wiring | carries those names straight to frontal |
| **STS** | binds a sight to its sound | one attention layer | trained by v2.B | mixes picture and sound tokens |
| **POT junction** | brings the streams together | attention readout | trained by v2.B | fuses everything into one vector |
| **Frontal lobe** | decides, names, sets expectations | SigLIP 2 text | frozen transformer (Google) | scores that vector against 1,629 names, then asks again: 3 passes |
| **Hippocampus** | stores and recalls experiences | memory search + small networks (entorhinal, CA1) | trained by v2.B | the 32 nearest of 339,364 memories vote; CA1 sets how much that counts |
| **Amygdala** | judges value, can stop an action | 289-weight network | trained by v2.B | GO, or HOLD: "not sure" |
| **Motor cortex** | acts | no network | output | says the answer |

That is 1.23 billion frozen weights that other people trained, and 3.30 million that v2.B trained to connect them.

**One percept, start to finish:** eyes and ears → thalamus → occipital, parietal and temporal lobes → ventral and dorsal streams → STS → POT ⇄ frontal, three times → hippocampus → amygdala → motor.

## 5. How much of a copy is it?

**It copies the brain's plan, not its machinery.** What matches is which part does which job, what connects to what, the feedback loop, memory as recall by similarity, and a separate part that can say stop.

What doesn't match:

- **Units.** These are numbers updated in steps, not cells firing spikes over time.
- **Learning.** The lobes were trained in advance, by gradients, on web data. v2.B's weights don't change as you use it. It only gains memories when you teach it.
- **Scale and scope.** There is no speech, movement, emotion, body or language, and no cerebellum. Grey parts of the 3D brain have no network in them.
- **Placement is a choice.** "Occipital ends at block 13" is a decision, not a measurement. The lobe borders drawn on the 3D surface are approximate.
- **Two hemispheres, one set of networks.** The 3D view shows the same networks in both halves. A real brain's halves differ.
- **The anatomy doesn't always pay.** On CIFAR-100 the cortex alone scores 91.3% and the whole system, memory included, 91.4%. On classes it never trained on, v2.B's training made it worse: 75.9%, against 79.5% before. The rest of the measurements, good and bad, are in the [README](README.md).

## 6. See it run

```
python -m v2b.dashboard
```

Load a picture **and** a sound, press PERCEIVE, and open **BRAIN 3D**. With both senses, every lobe lights up. With only a picture, the hearing path stays dark, because nothing flows through it.

- **lines** opens the real networks inside the brain. Click a region to fly in.
- **spin** turns it once every 8 seconds.
- While the model is working, lobes flash as each one really runs. Afterwards the percept is replayed slowly, region by region along the wiring, with each pass's own activity. The caption gives each region's real time in milliseconds.

| Every lobe at work | Inside the ventral stream |
|---|---|
| ![Both hemispheres, lines mode](shots/brain_lines.png) | ![The real units and weights of the ventral stream](shots/brain_inside_ventral.png) |
