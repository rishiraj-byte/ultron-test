"""
circuits.py -- each region's own network, small enough to draw.

BRAIN 3D's line mode stands a network open inside every lobe. This file says
what is in it, and all of it is read back from the model:

    a unit   is one real unit of that network, named by its index
    a line   is one real number of a weight matrix, between the two units it joins
    light    is what the unit did on this percept

A lobe has far more units than can be drawn (4,304 MLP neurons in ONE of
SigLIP's 27 blocks, and 9.9 million weights around them), so each layer shows
WIDTH of them: the most active on this percept, and as many again spread evenly
over the rest, so quiet neurons are seen being quiet.

THE LOBES ARE TRANSFORMERS, and in a transformer the units an MLP neuron reads
and writes are the channels of the residual stream. So a lobe is drawn as
stream -> neurons -> stream -> neurons ..., for three of its blocks. The lines
are fc1's weights on the way in and fc2's on the way out. Blocks between the
drawn ones also write to the stream, and attention moves it about; neither is
drawn.

HOOKS ONLY WATCH. Probe records means while a percept runs and is removed
after it; no module's output is changed. It also notes when each region really
ran: BRAIN 3D flashes a lobe at the moment it computes, and prints how long it
took under the slowed-down replay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from v2b import config_v2b as C
from v2b.memory import CA1, Amygdala

WIDTH = 26                       # units drawn per layer
BLOCKS = 3                       # transformer blocks drawn per lobe
MEMORIES = 14                    # recalled memories drawn
NAMES = 16                       # of frontal's names


@dataclass
class Layer:
    label: str
    units: np.ndarray            # which of the layer's units these are
    total: int                   # how many it really has
    act: np.ndarray              # what each did (signed, the layer's own scale)
    lit: np.ndarray              # the same as light, 0..1
    names: list | None = None    # units that mean something by themselves


@dataclass
class Link:
    a: int                       # from layer a
    b: int                       # to layer b
    weight: np.ndarray           # to x from: the real weights
    source: str                  # the matrix they were read from


@dataclass
class Circuit:
    region: str
    layers: list = field(default_factory=list)
    links: list = field(default_factory=list)
    live: bool = False


def _numpy(x) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def mlp_of(block):
    """A transformer block's two MLP matrices: the one that widens and the one
    that narrows back. Found by shape, so any family of network works."""
    linears = [m for m in block.modules() if isinstance(m, torch.nn.Linear)]
    for up in linears:
        if up.out_features > 1.5 * up.in_features:
            for down in linears:
                if down.in_features == up.out_features and down.out_features == up.in_features:
                    return up, down
    return None


def drawn_blocks(blocks) -> list:
    """BLOCKS blocks spread over a lobe's longest run of equal width. CLAP's
    stages double in width, and its stream is not one stream across them."""
    widths = [mlp_of(b)[0].in_features if mlp_of(b) else 0 for b in blocks]
    best = max((w for w in set(widths) if w), key=lambda w: (widths.count(w), w))
    run = [i for i, w in enumerate(widths) if w == best]
    return [run[i] for i in np.unique(np.linspace(0, len(run) - 1, BLOCKS).round().astype(int))]


def lobes(brain) -> dict:
    """lobe -> (its blocks, the number its first block goes by)."""
    v = brain.vision
    return {"occipital": (v.occipital_blocks, 1), "ventral": (v.it_blocks, v.split + 1),
            "parietal": (brain.parietal.blocks, 1), "temporal": (brain.temporal.blocks, 1)}


class Probe:
    """While open, records what went into and came out of the drawn layers:
    each unit's mean over the tokens (or cells) of the first sample."""

    def __init__(self, brain, now: dict | None = None):
        self.brain, self.handles = brain, []
        self.seen: dict = {}
        #  region -> [[started, finished], ...] in ms since the probe opened.
        self.runs: dict = {}
        #  region -> when it last computed (monotonic), for whoever is watching live.
        self.now = {} if now is None else now

    def _clock(self, region, first, last=None) -> None:
        """Notes when `region` runs: from `first` starting to `last` finishing.
        The GPU is waited for on both sides, or this would time the queueing."""
        def mark():
            if self.brain.device.type == "cuda":
                torch.cuda.synchronize()
            self.now[region] = time.monotonic()
            return 1000 * (time.perf_counter() - self.opened)

        def start(_, inputs):
            #  The dorsal stream and STS run on zeros when their sense is
            #  missing. That is no signal, so it is not a run.
            if any(torch.is_tensor(x) and x.is_floating_point() and bool(x.any()) for x in inputs):
                self.runs.setdefault(region, []).append([mark(), None])

        def end(*_):
            rows = self.runs.get(region)
            if rows and rows[-1][1] is None:
                rows[-1][1] = mark()
        self.handles.append(first.register_forward_pre_hook(start))
        self.handles.append((last or first).register_forward_hook(end))

    def _watch(self, key, module, take) -> None:
        def hook(_, inputs, output):
            x = take(inputs, output)
            if x is not None:
                x = x[0].detach().float()
                self.seen.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).mean(0).cpu().numpy())
        self.handles.append(module.register_forward_hook(hook))

    def __enter__(self):
        self.opened = time.perf_counter()

        def into(i, o):
            return i[0]

        def out(i, o):
            return o
        for lobe, (blocks, _) in lobes(self.brain).items():
            self._clock(lobe, blocks[0], blocks[-1])
            for index in drawn_blocks(blocks):
                up, down = mlp_of(blocks[index])
                self._watch((lobe, index, "in"), up, into)
                self._watch((lobe, index, "fired"), down, into)      # after the nonlinearity
                self._watch((lobe, index, "out"), down, out)
        cx = self.brain.cortex
        self._watch("dorsal.in", cx.dorsal.hidden, into)
        self._watch("STS.sight", cx.sts.identity, into)
        #  Called twice a pass: once for the whole sound, once for its 16 slices.
        self._watch("STS.sound", cx.sts.sound, lambda i, o: i[0] if i[0].dim() == 2 else None)
        self._watch("POT.query", cx.pot.ask, into)
        self._watch("POT.in", cx.pot.think, into)
        self._watch("POT.fired", cx.pot.think[2], into)
        self._watch("POT.fused", cx.pot.correct, into)
        self._watch("POT.out", cx.pot.correct, out)
        self._watch("TRN.in", cx.thalamus.trn, into)
        self._watch("TRN.out", cx.thalamus.trn, out)
        #  Frontal has no module of its own to time: naming is one product of
        #  POT's vector with the names' vectors, right after POT finishes.
        for region, first, last in (
                ("pulvinar", cx.thalamus.pulvinar, None), ("LGN", cx.thalamus.LGN, None),
                ("MGN", cx.thalamus.MGN, None), ("thalamus", cx.thalamus.trn, None),
                ("dorsal", cx.dorsal, None), ("STS", cx.sts, None), ("POT", cx.pot, None),
                ("hippocampus", self.brain.entorhinal.project, self.brain.ca1.comparator),
                ("amygdala", self.brain.amygdala.net, None)):
            self._clock(region, first, last)
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def last(self, key, frame: int | None = None):
        """What was recorded, or None. A familiar answer is read twice
        (expertise); the last three passes are the ones that answered."""
        rows = self.seen.get(key)
        if not rows:
            return None
        return rows[-1] if frame is None else rows[-C.FRONTAL_PASSES:][frame]


# ---------------------------------------------------------------------------
# Choosing units and reading their weights
# ---------------------------------------------------------------------------

def _pick(act, total: int, width: int = WIDTH) -> np.ndarray:
    """The most active half, and the rest spread evenly over the layer."""
    if total <= width:
        return np.arange(total)
    top = np.argsort(-np.abs(act))[:width // 2] if act is not None else np.zeros(0, int)
    rest = np.setdiff1d(np.linspace(0, total - 1, 2 * width).round().astype(int), top)
    rest = rest[np.linspace(0, len(rest) - 1, width - len(top)).round().astype(int)]
    return np.sort(np.concatenate([top, rest]))


def _layer(label, act, total, width=WIDTH, units=None, names=None, scale=None, fires=False) -> Layer:
    """`fires`: a neuron after its nonlinearity, lit only above zero. scale: the
    value that counts as fully lit; by default what the top half percent of
    the whole layer reached."""
    act = None if act is None else np.asarray(act, np.float32).reshape(-1)
    units = _pick(act, total, width) if units is None else np.asarray(units, int)
    if act is None:
        value = lit = np.zeros(len(units), np.float32)
    else:
        size = np.maximum(act, 0) if fires else np.abs(act)
        full = scale or max(float(np.quantile(size, 0.995)) if len(size) > 200 else float(size.max()), 1e-9)
        value, lit = act[units], np.clip(size[units] / full, 0, 1)
    return Layer(label, units, total, value, lit, [names[i] for i in units] if names is not None else None)


def _weights(matrix, to: Layer, frm: Layer) -> np.ndarray:
    rows = torch.as_tensor(to.units, device=matrix.device)
    cols = torch.as_tensor(frm.units, device=matrix.device)
    return _numpy(matrix[rows][:, cols])


def _lobe(name, blocks, first, probe) -> Circuit:
    out = Circuit(name)
    chosen = drawn_blocks(blocks)
    before = None
    for index in chosen:
        up, down = mlp_of(blocks[index])
        read = _layer("stream into block %d" % (first + index), probe and probe.last((name, index, "in")),
                      up.in_features)
        fired = _layer("MLP neurons, block %d" % (first + index), probe and probe.last((name, index, "fired")),
                       up.out_features, fires=True)
        out.layers += [read, fired]
        a = len(out.layers) - 2
        if before is not None:
            out.links.append(Link(a - 1, a, _weights(before.weight, read, out.layers[a - 1]), "fc2"))
        out.links.append(Link(a, a + 1, _weights(up.weight, fired, read), "fc1"))
        before = down
    last = _layer("written to the stream", probe and probe.last((name, chosen[-1], "out")), before.out_features)
    out.layers.append(last)
    out.links.append(Link(len(out.layers) - 2, len(out.layers) - 1,
                          _weights(before.weight, last, out.layers[-2]), "fc2"))
    out.live = any(layer.lit.any() for layer in out.layers)
    return out


def _chain(name, layers, matrices) -> Circuit:
    """Layers joined one after another; a matrix of None leaves a gap."""
    out = Circuit(name, layers)
    for i, (matrix, source) in enumerate(matrices):
        if matrix is not None:
            out.links.append(Link(i, i + 1, _weights(matrix, layers[i + 1], layers[i]), source))
    out.live = any(layer.lit.any() for layer in layers)
    return out


#  senses.image_stats, in order.
IMAGE_STATS = ("red", "green", "blue", "red spread", "green spread", "blue spread", "contrast", "edges")


def _columns(thought, node, label, frame=None):
    """One recorded column of the NETWORKS tab (None when it was silent)."""
    if thought is None:
        return None
    columns = thought.layers if frame is None else thought.pass_layers[frame]
    return dict(columns.get(node, [])).get(label)


def once(brain, thought=None, probe=None) -> dict:
    """The regions that work once per percept."""
    out = {name: _lobe(name, blocks, first, probe) for name, (blocks, first) in lobes(brain).items()}
    cx = brain.cortex
    for name, stats in (("pulvinar", "image stats"), ("LGN", "image stats"), ("MGN", "sound stats")):
        relay = getattr(cx.thalamus, name)
        size = relay.hidden.in_features
        out[name] = _chain(name, [
            _layer(stats, _columns(thought, name, stats), size, names=IMAGE_STATS if name != "MGN" else None),
            _layer("hidden", _columns(thought, name, "hidden"), relay.hidden.out_features, fires=True),
            _layer("gain", _columns(thought, name, "gain") if _columns(thought, name, stats) is not None else None,
                   1, scale=1.0, names=["gain"])],
            [(relay.hidden.weight, "hidden"), (relay.gain.weight, "gain")])
    out["hippocampus"] = _hippocampus(brain, thought)
    trace = thought.rag.get("amygdala") if thought is not None else None
    net = brain.amygdala.net
    out["amygdala"] = _chain("amygdala", [
        _layer("what it reads", list(trace["inputs"].values()) if trace else None, len(Amygdala.FEATURES),
               names=Amygdala.FEATURES, scale=1.0),
        _layer("hidden", trace["hidden"] if trace else None, C.VALUE_HIDDEN, fires=True),
        _layer("value", [trace["value_net"]] if trace else None, 1, names=["value"], scale=1.0)],
        [(net[0].weight, "hidden"), (net[2].weight, "value")])
    return out


def _hippocampus(brain, thought) -> Circuit:
    """POT's vector -> entorhinal key -> the memories recalled -> the names they
    vote for; then CA1's comparator, which says how much of that to use.

    A stored memory IS a row of weights: recall is one matrix product of the
    key with every stored key. So the lines into the memories are the stored
    keys themselves."""
    hippo, ca1 = brain.hippocampus, brain.ca1
    rag = thought.rag if thought is not None and thought.recalled else None
    recalled = rag["recalled"][:MEMORIES] if rag else []
    layer1 = _layer("POT's vector", rag["query"] if rag else None, brain.dims.embed)
    layer2 = _layer("entorhinal key", rag["key"] if rag else None, C.KEY_DIM)
    layers = [layer1, layer2]
    matrices = [(brain.entorhinal.project.weight, "entorhinal")]
    if len(hippo.bank_keys):
        at = (np.array([r["index"] for r in recalled]) if recalled
              else np.linspace(0, len(hippo.bank_keys) - 1, MEMORIES).astype(int))
        strength = np.array([r["strength"] for r in recalled], np.float32) if recalled else np.zeros(len(at), np.float32)
        labels = [r["label"] for r in recalled] if recalled else [brain.frontal.names[hippo.bank_labels[i]] for i in at]
        lit = np.clip(strength / max(float(strength.max()), 1e-9), 0, 1) ** 0.5
        memories = Layer("recalled memories", at, len(hippo.bank_keys), strength, lit, labels)
        votes = list(dict.fromkeys(labels))
        share = np.array([strength[[l == v for l in labels]].sum() for v in votes], np.float32)
        voted = Layer("memory's vote", np.arange(len(votes)), len(brain.frontal.names), share,
                      np.clip(share, 0, 1) ** 0.5, votes)
        layers += [memories, voted]
        matrices += [(None, ""), (None, ""), (None, "")]
    trace = rag["comparator"] if rag else None
    layers += [_layer("CA1 comparator reads", list(trace["inputs"].values()) if trace else None,
                      len(CA1.GATE_FEATURES), names=CA1.GATE_FEATURES, scale=1.0),
               _layer("hidden", trace["hidden"] if trace else None, C.GATE_HIDDEN, fires=True),
               _layer("memory's share", [trace["weight"]] if trace else None, 1, names=["share"], scale=1.0)]
    if len(matrices) == 1:
        matrices.append((None, ""))
    matrices += [(ca1.comparator[0].weight, "comparator"), (ca1.comparator[2].weight, "comparator")]
    out = _chain("hippocampus", layers, matrices)
    if len(hippo.bank_keys):
        out.links.append(Link(1, 2, np.asarray(hippo.bank_keys[at][:, layer2.units], np.float32), "stored keys"))
        out.links.append(Link(2, 3, np.array([[s if l == v else 0.0 for l, s in zip(labels, np.maximum(strength, 1e-3))]
                                              for v in votes], np.float32), "vote"))
    return out


def each_pass(brain, thought=None, probe=None, frame: int = C.FRONTAL_PASSES - 1) -> dict:
    """The regions in the loop with frontal, on one of its passes."""
    cx, out = brain.cortex, {}

    def seen(key):
        return probe.last(key, frame) if probe is not None else None
    d = cx.dorsal
    out["dorsal"] = _chain("dorsal", [
        _layer("V4 + depth", seen("dorsal.in") if _columns(thought, "dorsal", "hidden", frame) is not None else None,
               d.hidden.in_features),
        _layer("hidden", _columns(thought, "dorsal", "hidden", frame), d.hidden.out_features, fires=True),
        _layer("where tokens", _columns(thought, "dorsal", "where tokens", frame), d.out.out_features)],
        [(d.hidden.weight, "hidden"), (d.out.weight, "out")])

    s = cx.sts
    sight, sound = _columns(thought, "STS", "sight", frame), _columns(thought, "STS", "sound", frame)
    tokens = _columns(thought, "STS", "what tokens", frame) if sight is not None or sound is not None else None
    layers = [_layer("sight, from IT", seen("STS.sight") if sight is not None else None, s.identity.in_features),
              _layer("sound, from auditory cortex", seen("STS.sound") if sound is not None else None,
                     s.sound.in_features),
              _layer("what tokens", tokens, C.STREAM_DIM)]
    sts = Circuit("STS", layers, live=tokens is not None)
    sts.links = [Link(0, 2, _weights(s.identity.weight, layers[2], layers[0]), "identity"),
                 Link(1, 2, _weights(s.sound.weight, layers[2], layers[1]), "sound")]
    out["STS"] = sts

    p = cx.pot
    out["POT"] = _chain("POT", [
        _layer("frontal's question", seen("POT.query"), p.ask.in_features),
        _layer("fused streams", seen("POT.in"), C.STREAM_DIM),
        _layer("neurons", seen("POT.fired"), 2 * C.STREAM_DIM, fires=True),
        _layer("to correct", seen("POT.fused"), C.STREAM_DIM),
        _layer("correction to frontal", seen("POT.out"), p.correct.out_features)],
        [(p.ask.weight, "ask"), (p.think[0].weight, "think"), (p.think[2].weight, "think"),
         (p.correct.weight, "correct")])

    trn = cx.thalamus.trn
    gates = seen("TRN.out")
    out["thalamus"] = _chain("thalamus", [
        _layer("from frontal", seen("TRN.in"), trn.in_features),
        _layer("TRN: each relay's gate", None if gates is None else 1 / (1 + np.exp(-gates)), 3, scale=1.0,
               names=list(cx.thalamus.NUCLEI))],
        [(trn.weight, "TRN")])
    out["frontal"] = _frontal(brain, thought, probe, frame)
    return out


def _frontal(brain, thought, probe, frame) -> Circuit:
    """Naming: POT's vector against every name's vector (the names' vectors ARE
    the weights), and the question the best names put to POT for the next pass."""
    words, names = brain.frontal.words, brain.frontal.names
    vector = scores = query = None
    if thought is not None:
        vector = _columns(thought, "frontal", "from POT", frame)
        scores = _columns(thought, "frontal", "name scores", frame)
        if frame + 1 < C.FRONTAL_PASSES and probe is not None:
            query = probe.last("POT.query", frame + 1)
    if scores is not None:
        at = np.argsort(-scores)[:NAMES]
        given = scores[at]
        lit = np.clip(given, 0, 1) ** 0.5
        #  The units that carry the winner: v_i x its weight, then the plain strongest.
        carried = vector * _numpy(words[int(at[0])])
        units = np.unique(np.concatenate([np.argsort(-carried)[:WIDTH // 2], _pick(vector, len(vector), WIDTH // 2)]))
    else:
        at = np.linspace(0, len(names) - 1, NAMES).astype(int)
        given = lit = np.zeros(len(at), np.float32)
        units = None
    frm = _layer("from POT", vector, brain.dims.embed, units=units)
    named = Layer("names", at, len(names), given, lit, [names[i] for i in at])
    back = _layer("next question", query, brain.dims.embed)
    out = Circuit("frontal", [frm, named, back], live=scores is not None)
    out.links = [Link(0, 1, _weights(words, named, frm), "name vectors"),
                 Link(1, 2, _weights(words, named, back).T, "name vectors")]
    return out


def read(brain, thought=None, probe=None) -> list:
    """[{region: Circuit}] for each of frontal's passes. Without a percept: the
    same networks at rest, once."""
    fixed = once(brain, thought, probe)
    if thought is None:
        return [{**fixed, **each_pass(brain)}] * C.FRONTAL_PASSES
    return [{**fixed, **each_pass(brain, thought, probe, k)} for k in range(C.FRONTAL_PASSES)]
