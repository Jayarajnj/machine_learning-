# %% [markdown]
# # Multi-DB research chat: retrieval pipeline (step 2)
# Per turn: vector + BM25 per DB -> RRF fusion -> (+ carried-over chunks) -> ONE batched
# cross-encoder rerank across all DBs -> shared threshold -> top-k per DB.
# Needs `research_retrieval_core.py` in the same folder (or paste its cells above this one
# and delete the import below).  Optional: `pip install sentence-transformers`.

# %%
from __future__ import annotations

import heapq
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Optional, Protocol

from research_dedupe import Deduper
from research_retrieval_core import Chunk, ChromaRetriever, DBRegistry

log = logging.getLogger("research_pipeline")


# %% [markdown]
# ## Cell 1: BM25 (lexical search) and rank fusion
# Self-contained BM25 built in memory from the DB's documents (read-only; nothing is
# written back). Keyword hits matter for research: exact terms, names, acronyms, numbers.

# %%
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list:
    return _TOKEN.findall((text or "").lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list = []
        self.doc_len: list = []
        self.avgdl = 0.0
        self.postings: dict = defaultdict(list)   # term -> [(doc_idx, tf)]
        self.idf: dict = {}

    def build(self, ids: list, texts: list) -> "BM25Index":
        self.ids = list(ids)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            tf: dict = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, f in tf.items():
                self.postings[t].append((i, f))
        n = len(self.ids)
        self.avgdl = (sum(self.doc_len) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}
        return self

    def search(self, query: str, k: int = 30) -> list:
        """Returns [(id, score)] best first."""
        if not self.ids:
            return []
        scores: dict = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                scores[i] += idf * f * (self.k1 + 1) / (f + norm)
        top = heapq.nlargest(k, scores.items(), key=lambda kv: kv[1])
        return [(self.ids[i], s) for i, s in top]


def rrf_fuse(rank_lists: list, k: int = 60) -> dict:
    """Reciprocal Rank Fusion. rank_lists: lists of ids, best first. Returns {id: score}."""
    fused: dict = defaultdict(float)
    for ranks in rank_lists:
        for pos, cid in enumerate(ranks, 1):
            fused[cid] += 1.0 / (k + pos)
    return dict(fused)


# %% [markdown]
# ## Cell 2: rerankers
# Cross-encoder scores are comparable across DBs (same model, same query), which is what
# makes one shared threshold meaningful. Raw ms-marco logits are squashed with a sigmoid
# to 0..1, so `min_score` is easy to reason about.

# %%
class Reranker(Protocol):
    def score(self, query: str, texts: list) -> list: ...


def _sigmoid(x: float) -> float:
    x = max(-50.0, min(50.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 sigmoid: bool = True, batch_size: int = 32, max_length: int = 512,
                 device: Optional[str] = None):
        self.model_name, self.sigmoid = model_name, sigmoid
        self.batch_size, self.max_length, self.device = batch_size, max_length, device
        self._model = None                      # loaded lazily on first use

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, max_length=self.max_length,
                                       device=self.device)
        return self._model

    def score(self, query: str, texts: list) -> list:
        if not texts:
            return []
        raw = self._load().predict([(query, t) for t in texts],
                                   batch_size=self.batch_size, show_progress_bar=False)
        return [_sigmoid(float(s)) if self.sigmoid else float(s) for s in raw]


class KeywordOverlapReranker:
    """Offline stand-in for tests/demos: fraction of query terms found in the text."""
    def score(self, query: str, texts: list) -> list:
        q = set(tokenize(query))
        out = []
        for t in texts:
            toks = set(tokenize(t))
            out.append(len(q & toks) / len(q) if q else 0.0)
        return out


# %% [markdown]
# ## Cell 3: the pipeline
# * `carry_over`: chunks from earlier turns. They are NOT trusted blindly: they join the
#   candidate pool and must survive the same rerank + threshold as fresh chunks.
# * Passing `where=` (metadata filter) turns off BM25 and carry-over for that call,
#   because neither can honour arbitrary Chroma filters.

# %%
@dataclass
class PipelineConfig:
    vector_k: int = 30            # vector candidates per DB
    bm25_k: int = 30              # keyword candidates per DB
    fused_k: int = 20             # candidates per DB sent to the reranker
    top_k_per_db: int = 5         # max chunks kept per DB
    min_score: float = 0.3        # shared relevance threshold (0..1 with sigmoid). TUNE ON REAL DATA
    carry_over_per_db: int = 5    # max earlier-turn chunks re-entered per DB
    use_bm25: bool = True
    rrf_k: int = 60
    bm25_max_docs: int = 200_000  # above this a DB falls back to vector-only (memory guard)
    dedupe: bool = True           # collapse near-identical chunks (within and across DBs) before the top-k cut


@dataclass
class PipelineResult:
    grouped: dict = field(default_factory=dict)       # {db: [Chunk, ...]} best first
    carried_uids: set = field(default_factory=set)    # kept chunks that came from earlier turns
    stats: dict = field(default_factory=dict)         # per-DB counts for debugging
    queries: list = field(default_factory=list)       # [(query, dbs_searched)] actually run
    trace: list = field(default_factory=list)         # multi-step events (plan / search / judge)
    duplicates: list = field(default_factory=list)    # near-duplicate chunks that were dropped (and what replaced them)

    def describe_queries(self) -> str:
        """The query that was searched, or per-DB queries when a multi-step plan was used."""
        if not self.queries:
            return ""
        if len(self.queries) == 1:
            return self.queries[0][0]
        return "; ".join(f"[{', '.join(dbs) or 'all'}] {q}" for q, dbs in self.queries)

    def flat(self) -> list:
        return [c for chunks in self.grouped.values() for c in chunks]

    @property
    def is_empty(self) -> bool:
        return not any(self.grouped.values())

    def summary(self) -> str:
        lines = []
        for db, s in self.stats.items():
            lines.append(f"{db}: vec={s['vector']} bm25={s['bm25']} fused={s['fused']} "
                         f"carried_in={s['carried_in']} reranked={s['reranked']} "
                         f"kept={s['kept']} dup={s.get('deduped', 0)} best={s['best']:.2f}")
        return "\n".join(lines)


class RetrievalPipeline:
    def __init__(self, registry: DBRegistry, reranker: Reranker,
                 config: Optional[PipelineConfig] = None, deduper: Optional[Deduper] = None):
        self.registry, self.reranker = registry, reranker
        self.cfg = config or PipelineConfig()
        self.deduper = deduper or Deduper()
        self._bm25: dict = {}

    # -- lexical index (built lazily, in memory) ------------------------------
    def _get_bm25(self, name: str) -> Optional[BM25Index]:
        if name in self._bm25:
            return self._bm25[name]
        retr: ChromaRetriever = self.registry.get(name)
        if retr.count() > self.cfg.bm25_max_docs:
            log.warning("DB %r has > %d chunks: BM25 disabled, vector-only.", name, self.cfg.bm25_max_docs)
            self._bm25[name] = None
            return None
        ids, texts = [], []
        for b_ids, b_texts in retr.iter_documents():
            ids += b_ids
            texts += b_texts
        self._bm25[name] = BM25Index().build(ids, texts)
        return self._bm25[name]

    def warm_up(self, names: Optional[list] = None) -> None:
        """Pre-build BM25 indexes so the first query isn't slow."""
        if self.cfg.use_bm25:
            for n in names or self.registry.names:
                self._get_bm25(n)

    # -- candidates for one DB --------------------------------------------------
    def _fuse_for_db(self, name: str, query: str, vec_chunks: list, where: Optional[dict]):
        by_id = {c.id: c for c in vec_chunks}
        rank_lists = [[c.id for c in vec_chunks]]
        n_bm25 = 0
        if self.cfg.use_bm25 and not where:
            idx = self._get_bm25(name)
            if idx is not None:
                hits = idx.search(query, self.cfg.bm25_k)
                n_bm25 = len(hits)
                missing = [i for i, _ in hits if i not in by_id]
                for c in self.registry.get(name).get_by_ids(missing):
                    by_id[c.id] = c
                for cid, s in hits:
                    if cid in by_id:
                        by_id[cid].scores["bm25"] = s
                rank_lists.append([i for i, _ in hits if i in by_id])
        fused = rrf_fuse(rank_lists, self.cfg.rrf_k)
        ordered = sorted(fused, key=fused.get, reverse=True)[: self.cfg.fused_k]
        for cid in ordered:
            by_id[cid].scores["rrf"] = fused[cid]
        return [by_id[i] for i in ordered], n_bm25

    # -- main entry ---------------------------------------------------------------
    def retrieve(self, query: str, carry_over: Optional[list] = None,
                 names: Optional[list] = None, where: Optional[dict] = None) -> PipelineResult:
        names = names or self.registry.names
        vec = self.registry.search_all(query, k=self.cfg.vector_k, names=names, where=where)

        candidates: dict = {}
        stats: dict = {}
        carried_uids: set = set()
        for name in names:
            cands, n_bm25 = self._fuse_for_db(name, query, vec.get(name, []), where)
            stats[name] = {"vector": len(vec.get(name, [])), "bm25": n_bm25,
                           "fused": len(cands), "carried_in": 0}
            seen = {c.id for c in cands}
            if carry_over and not where:
                for c in carry_over:
                    if c.db == name and c.id not in seen and stats[name]["carried_in"] < self.cfg.carry_over_per_db:
                        cands.append(replace(c, scores=dict(c.scores)))   # copy: never mutate old turn's chunk
                        seen.add(c.id)
                        carried_uids.add(c.uid)
                        stats[name]["carried_in"] += 1
            candidates[name] = cands

        # ONE batched rerank across all DBs
        pairs = [(n, c) for n, cs in candidates.items() for c in cs]
        scores = self.reranker.score(query, [c.text for _, c in pairs]) if pairs else []
        for (_, c), s in zip(pairs, scores):
            c.scores["rerank"] = float(s)

        ranked_all = {n: sorted(candidates[n], key=lambda c: c.scores.get("rerank", 0.0), reverse=True) for n in names}
        passing = {n: [c for c in ranked_all[n] if c.scores.get("rerank", 0.0) >= self.cfg.min_score] for n in names}
        duplicates: list = []
        if self.cfg.dedupe:                      # before the top-k cut, so a freed slot is refilled by the next best
            passing, duplicates = self.deduper.dedupe(passing)
        grouped: dict = {}
        for name in names:
            kept = passing[name][: self.cfg.top_k_per_db]
            grouped[name] = kept
            ranked = ranked_all[name]
            stats[name].update(reranked=len(ranked), kept=len(kept),
                               deduped=sum(1 for r in duplicates if r["dropped_db"] == name),
                               best=ranked[0].scores.get("rerank", 0.0) if ranked else 0.0)

        kept_uids = {c.uid for cs in grouped.values() for c in cs}
        return PipelineResult(grouped=grouped, carried_uids=carried_uids & kept_uids, stats=stats,
                              queries=[(query, tuple(names))], duplicates=duplicates)


# %% [markdown]
# ## Cell 4: offline smoke test (no DB, no model download)

# %%
def _smoke_test():
    from research_retrieval_core import _FakeCollection, render_context

    papers = _FakeCollection([
        ("p1", "Adaptation costs rise sharply under high emissions.", {"source": "climate_2023.pdf", "page": 14}),
        ("p2", "Sea level rise threatens coastal cities.", {"source": "climate_2023.pdf", "page": 20}),
        ("p3", "Limitations: sparse data for small island states limits the analysis.",
         {"source": "climate_2023.pdf", "page": 31}),
        ("p4", "Unrelated notes about cafeteria menus.", {"source": "misc.txt"}),
    ], metadata={"hnsw:space": "cosine"})
    reports = _FakeCollection([
        ("r1", "Budget overruns were reported in the third quarter.", {"report_title": "Q3 Review"}),
    ])

    reg = DBRegistry().add(ChromaRetriever("papers", papers)).add(ChromaRetriever("reports", reports))
    # vector_k=2 -> the fake vector search only returns p1,p2, so p3 can ONLY arrive via BM25
    pipe = RetrievalPipeline(reg, KeywordOverlapReranker(),
                             PipelineConfig(vector_k=2, min_score=0.3, top_k_per_db=3))

    q1 = "limitations of the analysis for small island states"
    r1 = pipe.retrieve(q1)
    print("TURN 1:", q1, "\n" + r1.summary() + "\n")
    print(render_context(r1.grouped))
    assert [c.id for c in r1.grouped["papers"]] == ["p3"], "BM25-only hit should be found and kept"
    assert r1.grouped["reports"] == [], "irrelevant DB should return nothing"

    q2 = "what about emissions costs"
    r2 = pipe.retrieve(q2, carry_over=r1.flat())
    print("\nTURN 2:", q2, "\n" + r2.summary() + "\n")
    print(render_context(r2.grouped))
    ids2 = [c.id for c in r2.grouped["papers"]]
    assert "p1" in ids2 and "p3" not in ids2, "stale carried chunk must be dropped, fresh relevant kept"

    q3 = "limitations of the analysis for small island states"
    r3 = pipe.retrieve(q3, names=["papers"])
    assert list(r3.grouped) == ["papers"], "DB subset respected"
    r4 = pipe.retrieve(q3, carry_over=r1.flat(), where={"page": 31})
    assert r4.stats["papers"]["bm25"] == 0 and r4.stats["papers"]["carried_in"] == 0, "where= disables BM25 + carry-over"
    print("\nAll pipeline checks passed.")


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()


# %% [markdown]
# ## Real usage
# ```python
# reg = DBRegistry()
# reg.add(ChromaRetriever.from_path("papers", "/path/to/chroma", "papers_collection"))
# pipe = RetrievalPipeline(reg, CrossEncoderReranker())      # T4: pass device="cuda"
# pipe.warm_up()
# res = pipe.retrieve("standalone query here", carry_over=session_working_set)
# print(res.summary())                 # tune min_score by looking at the 'best' and kept counts
# working_set = res.flat()             # store for the next turn
# ```
