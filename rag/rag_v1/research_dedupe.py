
# %% [markdown]
# # Multi-DB research chat: near-duplicate removal (step 9)
# The same text often lives in more than one place (an email attachment that is also a policy document,
# a quoted reply, two copies of a PDF). Without this, both copies fill the top-k and the prompt.
# `Deduper` collapses near-identical chunks, within a DB and across DBs, keeping the best one and noting
# where else the text appears (`chunk.also_in`), so provenance (e.g. the email that carried it) is not lost.
#
# Deliberately conservative: two chunks are only "the same" when
#   * their word 3-gram overlap is high (Jaccard >= 0.8) or one is almost entirely inside the other, AND
#   * they contain the same numbers (a policy that says "3 days" is NOT a duplicate of one that says "2 days"), AND
#   * their version/revision metadata does not differ, AND
#   * both are long enough (short lines such as "Approved." or signatures are never merged).
# Text-based on purpose: embeddings from different DBs/models are not comparable. Needs research_retrieval_core.

# %%
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Optional

from research_retrieval_core import Chunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list:
    return _TOKEN.findall((text or "").lower())


@dataclass
class DedupeConfig:
    enabled: bool = True
    jaccard: float = 0.8              # word-3-gram overlap that counts as "the same text"
    containment: float = 0.9          # share of the smaller chunk found inside the larger one
    shingle: int = 3
    min_tokens: int = 12              # shorter chunks are never merged (boilerplate lines are not duplicates)
    score_tolerance: float = 0.05     # rerank scores this close count as equal when choosing which copy to keep
    db_priority: tuple = ()           # most authoritative DB first, e.g. ("policies", "emails"): wins ties
    guard_keys: tuple = ("version", "revision", "doc_version", "effective_date")   # differing values = not a duplicate
    cross_db: bool = True
    within_db: bool = True


@dataclass
class _Entry:
    chunk: Chunk
    pos: tuple                        # (db index, rank in its DB): keeps the original order stable
    shingles: Optional[frozenset]
    nums: frozenset
    also_in: list


class Deduper:
    def __init__(self, config: Optional[DedupeConfig] = None):
        self.cfg = config or DedupeConfig()

    # -- features ------------------------------------------------------------------
    def _entry(self, chunk: Chunk, pos: tuple) -> _Entry:
        toks = _tokens(chunk.text)
        n = self.cfg.shingle
        sh = None
        if len(toks) >= self.cfg.min_tokens:
            sh = frozenset(tuple(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1)))
        nums = frozenset(t for t in toks if any(ch.isdigit() for ch in t))
        return _Entry(chunk, pos, sh, nums, list(chunk.also_in))

    @staticmethod
    def _label(c: Chunk) -> str:
        return f"{c.db}: {c.source}"

    def _prio(self, db: str) -> int:
        pr = self.cfg.db_priority
        return pr.index(db) if db in pr else len(pr)

    def _relation(self, a: _Entry, b: _Entry):
        """a = already kept, b = new. Returns (relation, similarity) or None.
        relation: 'same' | 'new_inside' (b is inside a) | 'kept_inside' (a is inside b)."""
        cfg = self.cfg
        if a.shingles is None or b.shingles is None:
            return None
        same_db = a.chunk.db == b.chunk.db
        if (same_db and not cfg.within_db) or (not same_db and not cfg.cross_db):
            return None
        for k in cfg.guard_keys:
            va, vb = a.chunk.metadata.get(k), b.chunk.metadata.get(k)
            if va is not None and vb is not None and va != vb:
                return None
        inter = len(a.shingles & b.shingles)
        if not inter:
            return None
        jacc = inter / len(a.shingles | b.shingles)
        if jacc >= cfg.jaccard and a.nums == b.nums:
            return "same", jacc
        in_b, in_a = inter / len(b.shingles), inter / len(a.shingles)
        if in_b >= cfg.containment and b.nums <= a.nums and len(a.shingles) > len(b.shingles):
            return "new_inside", in_b
        if in_a >= cfg.containment and a.nums <= b.nums and len(b.shingles) > len(a.shingles):
            return "kept_inside", in_a
        return None

    def _winner(self, kept: _Entry, new: _Entry, rel: str) -> _Entry:
        if rel == "new_inside":
            return kept                                  # the larger chunk carries everything the smaller one says
        if rel == "kept_inside":
            return new
        ks, ns = kept.chunk.scores.get("rerank", 0.0), new.chunk.scores.get("rerank", 0.0)
        if ks - ns > self.cfg.score_tolerance:
            return kept                                  # clearly the better match
        pk, pn = self._prio(kept.chunk.db), self._prio(new.chunk.db)
        if pn != pk:
            return new if pn < pk else kept              # the more authoritative DB wins a tie
        return new if len(new.chunk.text) > len(kept.chunk.text) else kept   # else the more complete copy

    # -- main ----------------------------------------------------------------------------
    def dedupe(self, ranked: dict):
        """ranked: {db: [Chunk, ...]} each list best first (chunks carry scores['rerank']).
        Returns ({db: [Chunk, ...]} without near-duplicates, [records of what was dropped])."""
        if not self.cfg.enabled:
            return {db: list(cs) for db, cs in ranked.items()}, []
        entries = [self._entry(c, (di, pi)) for di, (db, cs) in enumerate(ranked.items()) for pi, c in enumerate(cs)]
        entries.sort(key=lambda e: (-e.chunk.scores.get("rerank", 0.0), e.pos))
        kept: list = []
        records: list = []
        for e in entries:
            hit = None
            for i, k in enumerate(kept):
                rel = self._relation(k, e)
                if rel:
                    hit = (i, k, rel)
                    break
            if hit is None:
                kept.append(e)
                continue
            i, k, (rel, sim) = hit
            win, lose = (e, k) if self._winner(k, e, rel) is e else (k, e)
            win.also_in = list(dict.fromkeys(win.also_in + lose.also_in + [self._label(lose.chunk)]))
            kept[i] = win
            records.append({"dropped": lose.chunk.uid, "dropped_db": lose.chunk.db, "kept": win.chunk.uid,
                            "relation": rel, "similarity": round(sim, 3)})
        out = {db: [] for db in ranked}
        for e in sorted(kept, key=lambda e: e.pos):
            c = e.chunk
            if e.also_in != list(c.also_in):
                c = replace(c, also_in=e.also_in)
            out[c.db].append(c)
        return out, records


# %% [markdown]
# ## Offline smoke test

# %%
def _smoke_test():
    T1 = "Remote work policy: employees may work remotely up to three days per week with manager approval."
    COPY = "Attachment remote_policy.pdf: " + T1                    # an email attachment repeating the policy
    W = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima",
         "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
         "xray", "yankee", "zulu", "amber", "birch", "cedar", "dune", "ember", "fjord", "glade", "heath", "inlet",
         "jetty", "knoll", "lagoon", "marsh", "nectar"]

    def mk(cid, text, db, score, **meta):
        return Chunk(cid, text, db, dict(meta), f"{cid}.src", {"rerank": score})

    d = Deduper(DedupeConfig(db_priority=("policies", "emails")))

    # 1) cross-DB copy within the score tolerance: the authoritative DB wins, provenance is kept
    out, rec = d.dedupe({"emails": [mk("e5", COPY, "emails", 0.82)], "policies": [mk("p1", T1, "policies", 0.80)]})
    assert out["emails"] == [] and [c.id for c in out["policies"]] == ["p1"]
    assert out["policies"][0].also_in == ["emails: e5.src"] and rec[0]["relation"] == "same"

    # 2) clearly better score beats priority
    out, _ = d.dedupe({"emails": [mk("e5", COPY, "emails", 0.90)], "policies": [mk("p1", T1, "policies", 0.60)]})
    assert [c.id for c in out["emails"]] == ["e5"] and out["policies"] == [] and out["emails"][0].also_in == ["policies: p1.src"]

    # 3) different numbers are NOT duplicates, even with ~86% shingle overlap
    A = " ".join(W[:20]) + " limit 20 days " + " ".join(W[20:])
    B = " ".join(W[:20]) + " limit 25 days " + " ".join(W[20:])
    out, rec = d.dedupe({"a": [mk("x", A, "a", 0.9)], "b": [mk("y", B, "b", 0.9)]})
    assert len(out["a"]) == 1 and len(out["b"]) == 1 and rec == []
    out, rec = d.dedupe({"a": [mk("x", A, "a", 0.9)], "b": [mk("y", A, "b", 0.9)]})   # identical -> merged
    assert len(rec) == 1

    # 4) differing version metadata, and short boilerplate chunks, are never merged
    out, rec = d.dedupe({"a": [mk("x", T1, "a", 0.9, version="v1")], "b": [mk("y", T1, "b", 0.9, version="v2")]})
    assert rec == []
    out, rec = d.dedupe({"a": [mk("x", "Best regards, Sarah", "a", 0.9)], "b": [mk("y", "Best regards, Sarah", "b", 0.9)]})
    assert rec == []

    # 5) containment: the larger chunk wins, in either processing order
    BIG = T1 + " Exceptions require written approval from the department head and must be renewed every quarter."
    for s_small, s_big in ((0.9, 0.5), (0.5, 0.9)):
        out, rec = d.dedupe({"a": [mk("small", T1, "a", s_small)], "b": [mk("big", BIG, "b", s_big)]})
        assert [c.id for c in out["b"]] == ["big"] and out["a"] == [] and rec[0]["relation"] in ("kept_inside", "new_inside")
    # ... but not when the larger chunk adds a different number
    out, rec = d.dedupe({"a": [mk("small", T1, "a", 0.9)], "b": [mk("big", BIG + " Limit is 4.", "b", 0.5)]})
    assert rec == [] or rec[0]["relation"] != "new_inside"

    # 6) within one DB, flags, order and disabling
    out, rec = d.dedupe({"a": [mk("x", T1, "a", 0.9), mk("other", " ".join(W[:15]), "a", 0.8), mk("y", T1, "a", 0.7)]})
    assert [c.id for c in out["a"]] == ["x", "other"] and rec[0]["dropped"] == "a::y"      # original order kept
    assert Deduper(DedupeConfig(within_db=False)).dedupe({"a": [mk("x", T1, "a", 0.9), mk("y", T1, "a", 0.7)]})[1] == []
    assert Deduper(DedupeConfig(cross_db=False)).dedupe({"a": [mk("x", T1, "a", 0.9)], "b": [mk("y", T1, "b", 0.7)]})[1] == []
    inp = {"a": [mk("x", T1, "a", 0.9), mk("y", T1, "a", 0.7)]}
    out, rec = Deduper(DedupeConfig(enabled=False)).dedupe(inp)
    assert len(out["a"]) == 2 and rec == [] and inp["a"][0].also_in == []           # inputs are never mutated

    # 7) the pipeline frees the slot and refills it with the next best chunk (top_k=2)
    from research_pipeline import KeywordOverlapReranker, PipelineConfig, RetrievalPipeline
    from research_retrieval_core import ChromaRetriever, DBRegistry, _FakeCollection
    D3 = "Remote work approval: managers review days per week requests quarterly and record every approval decision."
    coll = _FakeCollection([("d1", T1, {}), ("d2", T1, {}), ("d3", D3, {})])
    reg = DBRegistry().add(ChromaRetriever("d", coll))
    q = "remote work policy days per week manager approval"
    on = RetrievalPipeline(reg, KeywordOverlapReranker(), PipelineConfig(min_score=0.3, top_k_per_db=2)).retrieve(q)
    off = RetrievalPipeline(reg, KeywordOverlapReranker(), PipelineConfig(min_score=0.3, top_k_per_db=2, dedupe=False)).retrieve(q)
    assert {c.id for c in on.grouped["d"]} == {"d1", "d3"} and on.stats["d"]["deduped"] == 1 and len(on.duplicates) == 1
    assert {c.id for c in off.grouped["d"]} == {"d1", "d2"}
    print("All dedupe checks passed.")


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()
