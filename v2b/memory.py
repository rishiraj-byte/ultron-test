"""
memory.py -- hippocampus (retrieval-augmented memory) and amygdala (value).

HIPPOCAMPUS, as retrieval-augmented recognition (RAG), in the anatomy's order:

    POT -> ENTORHINAL cortex   a trained projection of what POT sent frontal
                               into a memory key space. Trained so that things
                               of the same kind land near each other -- this is
                               what makes recall generalise past the exact
                               picture it stored.
        -> DG / CA3            the store: one key per training example,
                               searched exactly (one matrix product)
        -> CA1 / subiculum     READS what came back. The k nearest memories
                               vote for their labels, sharper for closer
                               matches (a trained temperature). Then CA1's
                               COMPARATOR -- a small trained network -- reads
                               how close the memories are, how much they
                               agree with each other and with cortex, and
                               decides how far to trust memory FOR THIS INPUT.
        -> frontal             answers with (1 - w) x cortex + w x memory.

    The comparator replaced one global trust. Fitted once for the whole
    validation set, that trust came out at 0.128 (round 9) and 0.233 (round
    10), and the answer was WORSE than memory alone where memory was the
    stronger side: round 10 ImageNet photos memory 86.5 / final 86.1, CIFAR
    91.3 / 91.2. It also could not tell a novel input from a familiar one
    except through one hand-set sigmoid on the nearest similarity, so memory
    -- which only holds trained classes -- dragged never-trained pictures
    toward them (round 10: cortex 77.8 -> final 74.7).

    EPISODES -- what YOU taught it -- take a separate, direct path: a
    stored episode that is (nearly) this same input votes for its label with
    a strength that fades with similarity. A taught item is one memory among
    ~340,000; through the comparator a correction could only ever be a nudge.

AMYGDALA, as learned value. It reads how sure cortex is, how sure memory is,
whether the two agree and how much memory was used, and outputs the
probability that the answer about to be given is GOOD (correct). Low value
makes motor cortex say "not sure" instead of asserting. Your GOOD/BAD tags
ride on top: an answer you marked bad for something that looked like this is
pushed away.

The trained parts here are small nn.Modules (entorhinal, CA1, amygdala); the
store itself is data, not weights -- which is why teaching it a new thing
needs no training at all.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2b import config_v2b as C


# ---------------------------------------------------------------------------
# The trained parts
# ---------------------------------------------------------------------------


class Entorhinal(nn.Module):
    """POT's vector -> a unit-length memory key."""

    def __init__(self, embed: int):
        super().__init__()
        self.embed = embed
        self.project = nn.Linear(embed, C.KEY_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.project(x), dim=-1)


class CA1(nn.Module):
    """The readout: recalled memories -> what memory says, and how far to trust it."""

    #  What the comparator reads. Every one is a number a reader of the
    #  dashboard can check against the recalled list and the two answers.
    GATE_FEATURES = ("closest memory", "mean recalled", "familiarity", "memory sure",
                     "memory spread", "cortex sure", "cortex margin", "cortex = memory",
                     "memory backs cortex", "cortex backs memory")

    def __init__(self):
        super().__init__()
        #  log-parameterised so it stays positive while training.
        self.log_sharpness = nn.Parameter(torch.tensor(math.log(C.MEMORY_SHARPNESS)))
        #  FAMILIARITY (CA1 as a match / mismatch detector): how close the
        #  nearest memory is, as 1 familiar .. 0 novel. Calibrated on the
        #  VALIDATION set's own similarities (train.py); one of the
        #  comparator's inputs, and what the dashboard calls "familiar".
        self.register_buffer("familiar_at", torch.tensor(-10.0))
        self.register_buffer("familiar_width", torch.tensor(1.0))
        self.comparator = nn.Sequential(nn.Linear(len(self.GATE_FEATURES), C.GATE_HIDDEN),
                                        nn.GELU(), nn.Linear(C.GATE_HIDDEN, 1))

    def familiarity(self, closest: torch.Tensor) -> torch.Tensor:
        """Nearest-memory similarity -> 1 familiar .. 0 novel."""
        return torch.sigmoid((closest - self.familiar_at) / self.familiar_width)

    @property
    def sharpness(self) -> torch.Tensor:
        return self.log_sharpness.exp()

    def vote(self, similarity: torch.Tensor, labels: torch.Tensor, vocab: int) -> torch.Tensor:
        """similarity, labels: N,k -> memory's answer as probabilities N,V."""
        strength = torch.softmax(similarity * self.sharpness, dim=-1)
        votes = torch.zeros(similarity.shape[0], vocab, device=similarity.device)
        return votes.scatter_add_(1, labels, strength)

    def gate_features(self, cortex_logits: torch.Tensor, memory: torch.Tensor,
                      similarity: torch.Tensor) -> torch.Tensor:
        """-> N x len(GATE_FEATURES), each roughly in 0..1."""
        p = cortex_logits.float().softmax(-1)
        top2 = p.topk(2, dim=-1).values
        c_arg, m_arg = p.argmax(-1), memory.argmax(-1)
        k = similarity.shape[-1]
        spread = (-(memory * memory.clamp_min(1e-9).log()).sum(-1) / math.log(k)
                  if k > 1 else torch.zeros(len(memory), device=memory.device))
        closest = similarity[:, 0]
        return torch.stack([closest, similarity.mean(-1), self.familiarity(closest),
                            memory.max(-1).values, spread, top2[:, 0], top2[:, 0] - top2[:, 1],
                            (c_arg == m_arg).float(),
                            memory.gather(1, c_arg[:, None]).squeeze(1),
                            p.gather(1, m_arg[:, None]).squeeze(1)], dim=-1)

    def weight(self, features: torch.Tensor) -> torch.Tensor:
        """The comparator: how far to trust memory for each input, 0..1."""
        return torch.sigmoid(self.comparator(features)).squeeze(-1)

    def fuse(self, cortex_logits: torch.Tensor, memory: torch.Tensor,
             similarity: torch.Tensor, use: float = 1.0):
        """-> (frontal's scores as log-probabilities, memory weight w, comparator inputs).

        frontal answers with (1 - w) x cortex + w x memory. A mixture of the
        two answers rather than a sum of their scores, so w reads directly as
        "how much of this answer came from memory".
        """
        features = self.gate_features(cortex_logits, memory, similarity)
        w = self.weight(features) * use
        mixed = (1 - w)[:, None] * cortex_logits.float().softmax(-1) + w[:, None] * memory
        return mixed.clamp_min(1e-12).log(), w, features


class Amygdala(nn.Module):
    """How likely the answer about to be given is GOOD. Learned."""

    FEATURES = ("cortex sure", "cortex margin", "cortex spread", "memory sure",
                "closest memory", "cortex = memory", "fused sure", "memory weight")

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(self.FEATURES), C.VALUE_HIDDEN),
                                 nn.GELU(), nn.Linear(C.VALUE_HIDDEN, 1))

    @staticmethod
    def features(cortex_logits, memory, fused_logits, closest, weight):
        """memory: probabilities, as CA1.vote returns them."""
        p = cortex_logits.float().softmax(-1)
        top2 = p.topk(2, dim=-1).values
        spread = -(p * p.clamp_min(1e-9).log()).sum(-1) / math.log(p.shape[-1])
        agree = (p.argmax(-1) == memory.argmax(-1)).float()
        return torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], spread,
                            memory.max(-1).values, closest, agree,
                            fused_logits.softmax(-1).max(-1).values, weight], dim=-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features)).squeeze(-1)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    id: int
    label: str
    kind: str            # "image" or "sound"
    valence: float       # +1 good, -1 bad, 0 not rated
    source: str
    when: float


class Hippocampus:
    """Consolidated memories (what it was trained on) + episodes (yours)."""

    def __init__(self, entorhinal: Entorhinal, directory=C.MEMORY_DIR):
        self.entorhinal = entorhinal
        self.directory = directory
        self.embed = entorhinal.embed
        # consolidated: one entorhinal key per training example, and its label
        self.bank_keys = np.zeros((0, C.KEY_DIM), np.float32)
        self.bank_labels = np.zeros(0, np.int64)
        self.bank_sources: list[str] = []
        self.known: set = set()
        self.problem = ""
        #  The taught-episode bar; brain.py sets the trained model's value.
        self.similar_at = C.EPISODE_SIMILARITY
        # episodic: what you taught it
        self.kept: list[Episode] = []
        self.kept_vectors = np.zeros((0, self.embed), np.float32)
        self.scratch: dict[int, tuple[Episode, np.ndarray]] = {}
        self._next = 1
        self._where = None
        self.load_episodes()

    # -- loading -------------------------------------------------------------
    def load_bank(self, path=C.MEMORY_BANK) -> None:
        """The store as train.py wrote it: keys, labels, where each came from.

        It used to hold every POT vector (339,364 x 1,152, 0.78 GB as float16)
        and re-key all of them through entorhinal on every start -- twice, and
        faiss kept a third copy of the keys. Only the keys are ever searched,
        so only the keys are stored (train.py writes them).
        """
        if not path.exists():
            return
        saved = np.load(path, allow_pickle=False)
        if "keys" not in saved.files:
            self.problem = ("%s predates the RAG reader -- rebuild it: "
                            "python -m v2b.train --refit" % path.name)
            return
        keys = saved["keys"]
        probe, probe_keys = saved["probe_vectors"], saved["probe_keys"]
        #  The keys are only meaningful to the entorhinal that made them. The
        #  file carries a few POT vectors with their keys to prove it.
        if keys.shape[1:] != (C.KEY_DIM,) or probe.shape[1:] != (self.embed,) or \
                not np.allclose(self.keys(probe), probe_keys, atol=2e-2):
            self.problem = "%s was keyed by a different entorhinal -- rebuild it" % path.name
            return
        self.bank_keys = keys.astype(np.float32)
        self.bank_labels = saved["labels"].astype(np.int64)
        self.bank_sources = [str(s) for s in saved["sources"]]
        self._where = None
        #  The names the store holds memories of: an answer among them is
        #  familiar, and is read with expertise (brain.perceive).
        self.known = set(np.unique(self.bank_labels).tolist())

    def index_of(self, source: str) -> int:
        """A stored memory's position, from its source id (each id is unique)."""
        if self._where is None:
            self._where = {s: i for i, s in enumerate(self.bank_sources)}
        return self._where.get(source, -1)

    def source(self, index: int) -> str:
        return self.bank_sources[index] if 0 <= index < len(self.bank_sources) else ""

    def load_episodes(self) -> None:
        meta = self.directory / "episodes.json"
        vectors = self.directory / "episodes.npy"
        if meta.exists() and vectors.exists():
            kept = [Episode(**row) for row in json.loads(meta.read_text())]
            saved = np.load(vectors).astype(np.float32)
            if saved.shape[1:] != (self.embed,):
                #  Taught under a different vision model: those vectors live
                #  in another space and would recall nonsense. Set aside.
                return
            self.kept, self.kept_vectors = kept, saved
            self._next = max([e.id for e in self.kept] + [0]) + 1

    def save_episodes(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "episodes.json").write_text(
            json.dumps([asdict(e) for e in self.kept], indent=1))
        np.save(self.directory / "episodes.npy", self.kept_vectors)

    @property
    def size(self) -> tuple[int, int]:
        return len(self.bank_labels), len(self.kept)

    # -- search ----------------------------------------------------------------
    @torch.no_grad()
    def keys(self, vectors: np.ndarray) -> np.ndarray:
        device = next(self.entorhinal.parameters()).device
        x = torch.from_numpy(np.atleast_2d(np.asarray(vectors, np.float32))).to(device)
        return self.entorhinal(x).float().cpu().numpy()

    def search(self, vector: np.ndarray, k: int = C.MEMORY_K):
        """One percept -> (its key, its cosine with EVERY stored key, the k nearest).

        The store read as one layer of units whose weights are the stored
        keys: the dashboard draws that whole layer, and the k recalled are
        exactly its k most active units. Exact search -- one matrix product
        over 339,364 x 256 keys, ~10 ms on the CPU.
        """
        if not len(self.bank_keys):
            return (np.zeros(C.KEY_DIM, np.float32), np.zeros(0, np.float32), [])
        key = self.keys(vector)[0]
        similarity = self.bank_keys @ key
        k = min(k, len(similarity))
        top = np.argpartition(-similarity, k - 1)[:k]
        top = top[np.argsort(-similarity[top])]
        recalled = [(float(similarity[i]), int(self.bank_labels[i]), int(i)) for i in top]
        return key, similarity, recalled

    def episode_scores(self, vector: np.ndarray) -> np.ndarray:
        """Cosine between this input and every episode you taught."""
        if not self.kept:
            return np.zeros(0, np.float32)
        v = np.asarray(vector, np.float32).reshape(-1)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        return self.kept_vectors @ v

    def episodes_like(self, vector: np.ndarray) -> list:
        """Your rated episodes that are (nearly) this same input: [(Episode, cosine)].

        Raw cosine between POT vectors, not entorhinal keys: the keys were
        trained to pull a whole CLASS together, and an episode must match the
        thing you taught, not everything of its kind.
        """
        scores = self.episode_scores(vector)
        return [(e, float(s)) for e, s in zip(self.kept, scores) if s >= self.similar_at]

    def strength(self, similarity: float) -> float:
        """1 for the same thing again, fading to 0 at the episode bar."""
        floor = self.similar_at
        return max(similarity - floor, 0.0) / (1.0 - floor)

    # -- episodes ------------------------------------------------------------
    def witness(self, vector: np.ndarray, label: str, kind: str, source: str) -> int:
        """Hold a new, unrated episode briefly. Unrated episodes fade."""
        episode = Episode(self._next, label, kind, 0.0, source, time.time())
        self._next += 1
        self.scratch[episode.id] = (episode, _unit(vector))
        while len(self.scratch) > C.SCRATCH_EPISODES:
            self.scratch.pop(next(iter(self.scratch)))
        return episode.id

    def consolidate(self, episode_id: int, valence: float,
                    label: str | None = None) -> Episode:
        if episode_id not in self.scratch:
            raise KeyError("episode %d has faded or was already kept" % episode_id)
        episode, vector = self.scratch.pop(episode_id)
        episode.valence = float(valence)
        if label:
            episode.label = label
        self._keep(episode, vector)
        return episode

    def remember(self, vector, label: str, kind: str, valence: float,
                 source: str) -> Episode:
        episode = Episode(self._next, label, kind, float(valence), source, time.time())
        self._next += 1
        self._keep(episode, _unit(vector))
        return episode

    def _keep(self, episode: Episode, vector: np.ndarray) -> None:
        self.kept.append(episode)
        self.kept_vectors = np.vstack([self.kept_vectors, vector[None]])
        self.save_episodes()

    def forget_episodes(self) -> None:
        self.kept, self.scratch = [], {}
        self.kept_vectors = np.zeros((0, self.embed), np.float32)
        self.save_episodes()


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)
