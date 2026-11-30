# %% [markdown]
# # Multi-DB research chat: multi-step retrieval (step 6)
# Wraps the single-shot `RetrievalPipeline` in a bounded research loop:
#   plan (split into sub-queries, each aimed at the DBs it suits)
#   -> retrieve per sub-query -> merge -> judge "is this enough?" -> (refine + retrieve again, max 2 rounds).
# Extra LLM calls are gated: a simple question with strong evidence costs ZERO extra calls.
# Needs research_retrieval_core / research_pipeline / research_llm in the same folder.

# %%
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from research_llm import LLM, _REFUSALS, clean_query, generate_json
from research_pipeline import PipelineResult, RetrievalPipeline, tokenize
from research_retrieval_core import Chunk, DBRegistry

log = logging.getLogger("research_multistep")


# %% [markdown]
# ## Cell 1: plan steps, config, helpers

# %%
@dataclass(frozen=True)
class Step:
    query: str                  # a standalone search query
    dbs: tuple = ()             # databases to search for this step; () = all of them


@dataclass
class MultiStepConfig:
    enabled: bool = True                 # False = behave exactly like the plain pipeline
    max_rounds: int = 2                  # search rounds (round 2 = refinement after the judge)
    max_subqueries: int = 3              # steps the planner may create
    max_new_queries: int = 2             # steps the judge may add for round 2
    plan: str = "auto"                   # "auto" (only complex-looking questions) | "always" | "never"
    judge: str = "auto"                  # "auto" | "always" | "never"
    judge_below: float = 0.5             # auto: judge when the best rerank score is below this
    plan_min_words: int = 22             # auto: questions at least this long count as complex
    final_top_k_per_db: Optional[int] = None   # None = the pipeline's top_k_per_db
    evidence_chars: int = 300            # per-chunk text shown to the judge
    max_query_chars: int = 300


_COMPLEX = re.compile(
    r"\b(compare[ds]?|comparison|versus|vs|differ\w*|both|between|contrast|"
    r"as well as|along with|in addition|relate[sd]? to|relationship)\b", re.I)


def needs_planning(query: str, min_words: int = 22) -> bool:
    """Cheap gate: comparisons, several questions, or long multi-part questions get a planning call."""
    return bool(_COMPLEX.search(query)) or query.count("?") > 1 or len(query.split()) >= min_words


def _qkey(q: str) -> str:
    return " ".join(sorted(set(tokenize(q))))


def _clean_steps(items, valid_dbs: set, max_steps: int, max_chars: int = 300) -> list:
    """Validate LLM-proposed steps: drop empty/long/refusal/duplicate queries and unknown DB names."""
    out, seen = [], set()
    for it in items or []:
        if isinstance(it, str):
            it = {"query": it, "dbs": []}
        if not isinstance(it, dict):
            continue
        q = clean_query(str(it.get("query", "")))
        if not q or len(q) > max_chars or q.lower().startswith(_REFUSALS):
            continue
        key = _qkey(q)
        if key in seen:
            continue
        raw = it.get("dbs") or []
        raw = [raw] if isinstance(raw, str) else raw
        dbs = tuple(d for d in (str(x).strip() for x in raw) if d in valid_dbs)
        seen.add(key)
        out.append(Step(q, dbs))
        if len(out) >= max_steps:
            break
    return out


# %% [markdown]
# ## Cell 2: planner and judge (both return JSON; any failure falls back safely)

# %%
PLANNER_SYSTEM = """You plan document searches for a research assistant. The databases are listed in the message.
Reply with ONLY JSON: {"steps": [{"query": "...", "dbs": ["name", ...]}]}
Rules:
- Use ONE step when the question is simple.
- Use at most 3 steps when the question has several parts, or compares or connects information that probably lives in different databases.
- Each step is a standalone search query. Write it the way the content of its target databases would phrase it (for example an email subject or a policy section title).
- "dbs" lists the databases that step should search, using only the names given. Use [] to search all of them.
- Keep names, numbers and acronyms exactly. Do not answer the question.

Example
Question: Compare what the emails say about remote work with the company policy   (databases: emails, policies)
{"steps": [{"query": "remote work days agreed engineering team", "dbs": ["emails"]}, {"query": "remote work policy days per week approval", "dbs": ["policies"]}]}"""

JUDGE_SYSTEM = """You check whether retrieved evidence is enough to answer a question.
Reply with ONLY JSON: {"enough": true or false, "missing": "what is missing", "queries": [{"query": "...", "dbs": ["name", ...]}]}
Rules:
- "enough" is true only if the evidence covers every part of the question.
- If false, give up to 2 NEW standalone search queries aimed at what is missing, with the databases to search ([] = all). Do not repeat earlier queries; use different wording or a different angle.
- Judge only from the evidence shown. Do not use outside knowledge."""


@dataclass
class Verdict:
    enough: bool
    missing: str
    steps: list


class Planner:
    def __init__(self, llm: LLM, max_steps: int = 3, max_query_chars: int = 300):
        self.llm, self.max_steps, self.max_query_chars = llm, max_steps, max_query_chars

    def plan(self, query: str, db_descriptions: dict) -> list:
        single = [Step(query, ())]
        dbs = "\n".join(f"- {n}: {d or '(no description)'}" for n, d in db_descriptions.items()) or "(none)"
        msgs = [{"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": f"Databases:\n{dbs}\n\nQuestion: {query}\nJSON:"}]
        try:
            obj = generate_json(self.llm, msgs, required_keys=("steps",), retries=1, max_tokens=300)
        except Exception as e:                                         # noqa: BLE001
            log.warning("Planner failed: %s", e)
            return single
        steps = _clean_steps(obj.get("steps"), set(db_descriptions), self.max_steps, self.max_query_chars)
        return steps or single


class Judge:
    def __init__(self, llm: LLM, max_new: int = 2, evidence_chars: int = 300, max_query_chars: int = 300):
        self.llm, self.max_new = llm, max_new
        self.evidence_chars, self.max_query_chars = evidence_chars, max_query_chars

    def judge(self, question: str, grouped: dict, searched: list, db_descriptions: dict) -> Optional[Verdict]:
        ev = []
        for db, chunks in grouped.items():
            ev.append(f"[{db}]")
            if not chunks:
                ev.append("  (no relevant results)")
            for i, c in enumerate(chunks, 1):
                ev.append(f"  <{db}#{i}> {c.source}: {' '.join(c.text.split())[: self.evidence_chars]}")
        done = "\n".join(f"- [{', '.join(d) or 'all'}] {q}" for q, d in searched)
        dbs = "\n".join(f"- {n}: {d or '(no description)'}" for n, d in db_descriptions.items())
        prompt = (f"Question: {question}\n\nDatabases:\n{dbs}\n\nQueries already searched:\n{done}\n\n"
                  f"Evidence:\n" + "\n".join(ev) + "\n\nJSON:")
        try:
            obj = generate_json(self.llm, [{"role": "system", "content": JUDGE_SYSTEM},
                                           {"role": "user", "content": prompt}],
                                required_keys=("enough",), retries=1, max_tokens=300)
        except Exception as e:                                         # noqa: BLE001
            log.warning("Judge failed: %s", e)
            return None
        val = obj.get("enough")
        enough = val is True or str(val).strip().lower() in ("true", "yes")
        steps = [] if enough else _clean_steps(obj.get("queries"), set(db_descriptions),
                                               self.max_new, self.max_query_chars)
        return Verdict(enough, str(obj.get("missing", ""))[:200], steps)


# %% [markdown]
# ## Cell 3: the multi-step retriever
# Same call shape as `RetrievalPipeline.retrieve` and returns the same `PipelineResult` (plus
# `queries` and `trace`), so the session doesn't care which one it talks to.
# Merging: a chunk found by several queries keeps its BEST rerank score; each DB keeps its top-k.

# %%
def _best(res: PipelineResult) -> float:
    return max((c.scores.get("rerank", 0.0) for c in res.flat()), default=0.0)


class MultiStepRetriever:
    def __init__(self, pipeline: RetrievalPipeline, llm: LLM, registry: DBRegistry,
                 config: Optional[MultiStepConfig] = None):
        self.pipeline, self.llm, self.registry = pipeline, llm, registry
        self.cfg = config or MultiStepConfig()
        self.planner = Planner(llm, self.cfg.max_subqueries, self.cfg.max_query_chars)
        self.judge = Judge(llm, self.cfg.max_new_queries, self.cfg.evidence_chars, self.cfg.max_query_chars)

    # -- helpers -------------------------------------------------------------------
    def _plan(self, query: str, names: list, trace: list) -> list:
        mode = self.cfg.plan
        if mode == "never" or (mode == "auto" and not needs_planning(query, self.cfg.plan_min_words)):
            return [Step(query, ())]
        descs = {n: self.registry.descriptions().get(n, "") for n in names}
        steps = self.planner.plan(query, descs)
        trace.append({"type": "plan", "steps": [(s.query, list(s.dbs)) for s in steps]})
        return steps

    def _should_judge(self, merged: PipelineResult, n_searches: int) -> bool:
        mode = self.cfg.judge
        if mode == "never":
            return False
        if mode == "always":
            return True
        return n_searches > 1 or merged.is_empty or _best(merged) < self.cfg.judge_below

    def _merge(self, results: list, names: list, queries: list, trace: list) -> PipelineResult:
        top_k = self.cfg.final_top_k_per_db or self.pipeline.cfg.top_k_per_db
        best: dict = {n: {} for n in names}
        carried: set = set()
        for r in results:
            carried |= r.carried_uids
            for db, chunks in r.grouped.items():
                for c in chunks:
                    cur = best.setdefault(db, {}).get(c.id)
                    if cur is None or c.scores.get("rerank", 0.0) > cur.scores.get("rerank", 0.0):
                        best[db][c.id] = c
        ranked = {n: sorted(best[n].values(), key=lambda c: -c.scores.get("rerank", 0.0)) for n in names}
        removed: list = []
        if self.pipeline.cfg.dedupe:             # copies found by different sub-queries / DBs
            ranked, removed = self.pipeline.deduper.dedupe(ranked)
        grouped = {n: ranked[n][:top_k] for n in names}
        stats = {}
        for n in names:
            agg = {"vector": 0, "bm25": 0, "fused": 0, "carried_in": 0, "reranked": 0, "deduped": 0}
            for r in results:
                s = r.stats.get(n)
                if s:
                    for k in agg:
                        agg[k] += s.get(k, 0)
            agg["deduped"] += sum(1 for r in removed if r["dropped_db"] == n)
            agg["kept"] = len(grouped[n])
            agg["best"] = max((c.scores.get("rerank", 0.0) for c in grouped[n]), default=0.0)
            stats[n] = agg
        kept = {c.uid for cs in grouped.values() for c in cs}
        return PipelineResult(grouped=grouped, carried_uids=carried & kept, stats=stats,
                              queries=list(queries), trace=list(trace),
                              duplicates=[d for r in results for d in r.duplicates] + removed)

    # -- main entry ------------------------------------------------------------------
    def retrieve(self, query: str, carry_over: Optional[list] = None, names: Optional[list] = None,
                 where: Optional[dict] = None) -> PipelineResult:
        names = list(names or self.registry.names)
        if not self.cfg.enabled:
            return self.pipeline.retrieve(query, carry_over=carry_over, names=names, where=where)

        trace: list = []
        steps = self._plan(query, names, trace)
        results, searched, seen = [], [], set()
        rnd = 1
        while True:
            for st in steps:
                dbs = [d for d in (st.dbs or names) if d in names] or names
                res = self.pipeline.retrieve(st.query, carry_over=carry_over, names=dbs, where=where)
                results.append(res)
                searched.append((st.query, tuple(dbs)))
                seen.add(_qkey(st.query))
                trace.append({"round": rnd, "type": "search", "query": st.query, "dbs": list(dbs),
                              "kept": {d: len(res.grouped.get(d, [])) for d in dbs}, "best": round(_best(res), 3)})
            merged = self._merge(results, names, searched, trace)
            if rnd >= self.cfg.max_rounds or not self._should_judge(merged, len(searched)):
                break
            descs = {n: self.registry.descriptions().get(n, "") for n in names}
            verdict = self.judge.judge(query, merged.grouped, searched, descs)
            if verdict is None:
                break
            new_steps = [] if verdict.enough else [s for s in verdict.steps if _qkey(s.query) not in seen]
            trace.append({"round": rnd, "type": "judge", "enough": verdict.enough, "missing": verdict.missing,
                          "new_queries": [s.query for s in new_steps]})
            if not new_steps:
                break
            steps, rnd = new_steps, rnd + 1
        merged.trace = list(trace)
        return merged


# %% [markdown]
# ## Cell 4: offline smoke test (fake DBs, scripted LLM)

# %%
def _smoke_test():
    import json
    from research_llm import _ScriptedLLM
    from research_pipeline import KeywordOverlapReranker, PipelineConfig
    from research_retrieval_core import ChromaRetriever, _FakeCollection

    emails = _FakeCollection([
        ("e1", "Email from Sarah: remote work two days per week was agreed for the engineering team.", {"thread": "T-100"}),
        ("e2", "Email about the office party schedule and catering.", {"thread": "T-200"})])
    policies = _FakeCollection([
        ("p1", "Remote work policy: employees may work remotely up to three days per week with manager approval.",
         {"source": "remote_policy.pdf", "page": 2}),
        ("p2", "Expense policy: travel must be pre-approved.", {"source": "expenses.pdf"}),
        ("p3", "Security policy: VPN is required for remote access to company systems.", {"source": "security.pdf"})])
    reg = (DBRegistry().add(ChromaRetriever("emails", emails, description="Email conversations"))
           .add(ChromaRetriever("policies", policies, description="Company policies")))
    pipe = RetrievalPipeline(reg, KeywordOverlapReranker(), PipelineConfig(min_score=0.3))

    # gate + validation helpers
    assert needs_planning("Compare what the emails say with the policy")
    assert needs_planning("What is A? What is B?") and needs_planning("word " * 22)
    assert not needs_planning("How do I log in from home?")
    steps = _clean_steps(["plain string", {"query": "q2", "dbs": ["emails", "bogus"]}, {"query": "", "dbs": []},
                          {"query": "Plain String"}, 5, {"query": "x" * 400}], {"emails", "policies"}, 3)
    assert steps == [Step("plain string", ()), Step("q2", ("emails",))]

    # A) cross-DB question: one query per DB, judge says enough
    s1, s2 = "remote work days agreed engineering team", "remote work policy days per week approval"
    llm = _ScriptedLLM([json.dumps({"steps": [{"query": s1, "dbs": ["emails"]}, {"query": s2, "dbs": ["policies"]}]}),
                        '{"enough": true, "missing": "", "queries": []}'])
    res = MultiStepRetriever(pipe, llm, reg).retrieve("Compare what the emails say about remote work days with the policy")
    assert res.queries == [(s1, ("emails",)), (s2, ("policies",))] and len(llm.calls) == 2
    assert [c.id for c in res.grouped["emails"]] == ["e1"] and [c.id for c in res.grouped["policies"]] == ["p1"]
    assert res.describe_queries() == f"[emails] {s1}; [policies] {s2}"
    assert [e["type"] for e in res.trace] == ["plan", "search", "search", "judge"]
    assert "emails" in res.summary() and "policies" in res.summary()

    # B) nothing found -> judge proposes a refined query for round 2 -> found
    llm = _ScriptedLLM(['{"enough": false, "missing": "VPN rule", "queries": [{"query": "VPN required remote access", "dbs": ["policies"]}]}'])
    res = MultiStepRetriever(pipe, llm, reg).retrieve("How do I log in from home?")
    assert len(llm.calls) == 1                                       # no planner call: the question is simple
    assert res.queries == [("How do I log in from home?", ("emails", "policies")), ("VPN required remote access", ("policies",))]
    assert [c.id for c in res.grouped["policies"]] == ["p3"] and res.grouped["emails"] == []
    assert [e["type"] for e in res.trace] == ["search", "judge", "search"]

    # C) judge repeats an earlier query -> stop (no endless loop); still empty
    llm = _ScriptedLLM(['{"enough": false, "missing": "x", "queries": [{"query": "How do I log in from home?", "dbs": []}]}'])
    res = MultiStepRetriever(pipe, llm, reg).retrieve("How do I log in from home?")
    assert len(res.queries) == 1 and res.is_empty

    # D) simple question with strong evidence: zero extra LLM calls
    llm = _ScriptedLLM([])
    res = MultiStepRetriever(pipe, llm, reg).retrieve(s1)
    assert llm.calls == [] and [c.id for c in res.grouped["emails"]] == ["e1"]

    # E) planner returns garbage -> single plain step, no crash
    llm = _ScriptedLLM(["garbage", "garbage"])
    res = MultiStepRetriever(pipe, llm, reg).retrieve("Compare remote work days agreed engineering team with the rules")
    assert len(res.queries) == 1 and len(llm.calls) == 2

    # F) disabled -> plain pipeline, no LLM calls
    llm = _ScriptedLLM([])
    res = MultiStepRetriever(pipe, llm, reg, MultiStepConfig(enabled=False)).retrieve("Compare remote work with the policy")
    assert llm.calls == [] and res.queries == [("Compare remote work with the policy", ("emails", "policies"))]

    # G) a chunk found by two sub-queries is kept once, with its best score
    llm = _ScriptedLLM([json.dumps({"steps": [{"query": s1, "dbs": ["emails"]}, {"query": "remote work lunch menu", "dbs": ["emails"]}]}),
                        '{"enough": true, "missing": "", "queries": []}'])
    res = MultiStepRetriever(pipe, llm, reg).retrieve("Compare the remote work emails with the lunch menu emails")
    assert [c.id for c in res.grouped["emails"]] == ["e1"] and res.grouped["emails"][0].scores["rerank"] == 1.0
    assert res.grouped["policies"] == []                             # never searched
    # H) copies found by different sub-queries in different DBs are collapsed when the results are merged
    from research_dedupe import DedupeConfig, Deduper
    t1 = "Remote work policy: employees may work remotely up to three days per week with manager approval."
    rd = (DBRegistry().add(ChromaRetriever("emails", _FakeCollection([("m1", "Attachment remote_policy.pdf: " + t1, {})])))
          .add(ChromaRetriever("policies", _FakeCollection([("p1", t1, {})]))))
    pipe_d = RetrievalPipeline(rd, KeywordOverlapReranker(), PipelineConfig(min_score=0.3),
                               deduper=Deduper(DedupeConfig(db_priority=("policies", "emails"))))
    llm = _ScriptedLLM([json.dumps({"steps": [
        {"query": "remote work policy days per week manager approval", "dbs": ["emails"]},
        {"query": "remote work policy days per week manager approval employees", "dbs": ["policies"]}]}),
        '{"enough": true, "missing": "", "queries": []}'])
    res = MultiStepRetriever(pipe_d, llm, rd).retrieve("Compare the remote work attachment with the policy")
    assert res.grouped["emails"] == [] and [c.id for c in res.grouped["policies"]] == ["p1"]
    assert res.grouped["policies"][0].also_in and res.stats["emails"]["deduped"] == 1 and len(res.duplicates) == 1
    print("All multi-step checks passed.")


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()
