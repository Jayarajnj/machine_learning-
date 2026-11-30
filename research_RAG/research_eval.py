# %% [markdown]
# # Multi-DB research chat: evaluation harness (step 8)
# Turns "does it work?" into numbers. You write test conversations (JSON); the runner replays each one
# in a FRESH session (memory is session-only), checks every turn against what you expected, and reports:
#   * route accuracy (+ confusion matrix)        * retrieval recall / precision of the expected sources
#   * "should find nothing" correctness           * rewrite quality (standalone query contains X)
#   * answer checks, citation validity            * multi-step behaviour (queries, DBs searched)
#   * memory checks (preferences / focus / findings / unanswered)
#   * efficiency: LLM calls per turn (by role) and latency
# `run_sweep` replays the same cases under different settings (e.g. min_score) and tabulates the effect.
#
# CASE FORMAT (eval_cases_example.json):
#   [{"id": "...", "tags": ["..."], "turns": [{"user": "...", "names": [...]?, "where": {...}?,
#      "expect": {...}}]}]
# expect keys:
#   route            "retrieve" | "context_only" | "chitchat" | "clarify" | "general" | "memory"  (or a list of acceptable ones)
#   query_contains / query_not_contains   words the standalone search query must / must not contain
#   sources          [matcher, ...]   matcher = {"db":.., "id":.., "source_contains":.., "meta":{..}, "text_contains":..}
#   min_recall       fraction of `sources` that must be found (default 1.0)
#   no_sources       true -> no chunk may be shown (use for "not in the DBs" / unrelated questions)
#   cited_sources    true -> the answer must cite a chunk matching `sources` (or any chunk if no `sources`)
#   answer_contains / answer_not_contains / answer_regex
#   max_llm_calls / max_latency_s
#   queries_min / queries_max / dbs_searched    (multi-step: how many searches, which DBs were searched)
#   no_duplicates    true -> no two shown chunks may be near-identical (within or across DBs)
#   also_in          [text, ...] a shown chunk must list these places as other copies of its text
#   max_chunks       at most this many chunks may be shown
#   faithful         true -> every statement must be supported by its cited source; false -> something must be flagged
#   flags            [text, ...] flagged statements must mention each of these (for deliberately wrong answers)
#   max_prompt_tokens  the answering prompt may use at most this many tokens (as counted by the session's counter)
#   memory           {"preferences_contain": [..], "focus_contains": "..", "findings_min": n, "unanswered_contains": [..],
#                     "facts_absent": [..], "facts_contain": [..]}
# Invalid citation tags are ALWAYS a failure. Needs the other research_*.py files in the same folder.

# %%
from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

from research_dedupe import DedupeConfig, Deduper
from research_faith import FAITH_SYSTEM
from research_llm import REWRITE_SYSTEM
from research_multistep import JUDGE_SYSTEM, PLANNER_SYSTEM
from research_retrieval_core import Chunk
from research_router_memory import EXTRACT_SYSTEM, ROUTER_SYSTEM, SUMMARY_SYSTEM, chunk_refs


# %% [markdown]
# ## Cell 1: case loading and validation (clear errors, since you will write these by hand)

# %%
VALID_ROUTES = {"retrieve", "context_only", "chitchat", "clarify", "general", "memory"}
ALLOWED_EXPECT = {"route", "query_contains", "query_not_contains", "sources", "min_recall", "no_sources",
                  "cited_sources", "answer_contains", "answer_not_contains", "answer_regex", "max_llm_calls",
                  "max_latency_s", "queries_min", "queries_max", "dbs_searched", "memory",
                  "no_duplicates", "also_in", "max_chunks", "max_prompt_tokens", "faithful", "flags"}
ALLOWED_MEMORY = {"preferences_contain", "focus_contains", "findings_min", "unanswered_contains",
                  "facts_absent", "facts_contain"}
MATCHER_KEYS = {"db", "id", "source_contains", "meta", "text_contains"}


def validate_cases(cases) -> list:
    """Returns a list of human-readable problems (empty = valid)."""
    errs: list = []
    if not isinstance(cases, list) or not cases:
        return ["cases must be a non-empty list of conversations"]
    seen = set()
    for ci, case in enumerate(cases):
        cid = case.get("id") if isinstance(case, dict) else None
        where = f"case #{ci} ({cid!r})"
        if not isinstance(case, dict) or not cid or not isinstance(cid, str):
            errs.append(f"case #{ci}: needs a string 'id'")
            continue
        if cid in seen:
            errs.append(f"{where}: duplicate id")
        seen.add(cid)
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns:
            errs.append(f"{where}: 'turns' must be a non-empty list")
            continue
        for ti, turn in enumerate(turns):
            tw = f"{where} turn {ti + 1}"
            if not isinstance(turn, dict) or not isinstance(turn.get("user"), str) or not turn["user"].strip():
                errs.append(f"{tw}: needs a non-empty 'user' string")
                continue
            exp = turn.get("expect", {})
            if not isinstance(exp, dict):
                errs.append(f"{tw}: 'expect' must be an object")
                continue
            for k in exp:
                if k not in ALLOWED_EXPECT:
                    errs.append(f"{tw}: unknown expect key {k!r} (allowed: {sorted(ALLOWED_EXPECT)})")
            routes = exp.get("route")
            for r in ([routes] if isinstance(routes, str) else routes or []):
                if r not in VALID_ROUTES:
                    errs.append(f"{tw}: unknown route {r!r} (allowed: {sorted(VALID_ROUTES)})")
            for m in exp.get("sources", []) or []:
                if not isinstance(m, dict) or not m or set(m) - MATCHER_KEYS:
                    errs.append(f"{tw}: bad source matcher {m!r} (keys allowed: {sorted(MATCHER_KEYS)})")
            if "memory" in exp:
                bad = set(exp["memory"]) - ALLOWED_MEMORY if isinstance(exp["memory"], dict) else {"(not an object)"}
                if bad:
                    errs.append(f"{tw}: bad memory keys {sorted(bad)} (allowed: {sorted(ALLOWED_MEMORY)})")
            if exp.get("cited_sources") and exp.get("no_sources"):
                errs.append(f"{tw}: 'cited_sources' contradicts 'no_sources'")
    return errs


def load_cases(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    errs = validate_cases(cases)
    if errs:
        raise ValueError("Invalid eval cases:\n  - " + "\n  - ".join(errs))
    return cases


# %% [markdown]
# ## Cell 2: counting LLM calls by role (wrap your real LLM with this when building the session)

# %%
class CountingLLM:
    """Wraps any LLM adapter and counts calls per role: route / rewrite / plan / judge / extract / summary / answer."""
    _ROLES = {ROUTER_SYSTEM: "route", REWRITE_SYSTEM: "rewrite", PLANNER_SYSTEM: "plan",
              JUDGE_SYSTEM: "judge", EXTRACT_SYSTEM: "extract", SUMMARY_SYSTEM: "summary", FAITH_SYSTEM: "verify"}

    def __init__(self, llm):
        self.llm = llm
        self.counts: dict = defaultdict(int)

    def generate(self, messages, max_tokens: int = 512, temperature: float = 0.0) -> str:
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        self.counts[self._ROLES.get(system, "answer")] += 1
        return self.llm.generate(messages, max_tokens=max_tokens, temperature=temperature)


# %% [markdown]
# ## Cell 3: checking one turn

# %%
@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class TurnReport:
    case_id: str
    turn: int
    user: str
    tags: list
    route: str
    query: str
    answer: str
    checks: list
    metrics: dict

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def match_chunk(m: dict, c: Chunk) -> bool:
    """Does chunk `c` satisfy source matcher `m`? ids also match chunks inside an expanded passage."""
    if "db" in m and m["db"] != c.db:
        return False
    if "id" in m and m["id"] not in {c.id, *c.context_ids}:
        return False
    hay = (c.source + " " + " ".join(str(v) for v in c.metadata.values())).lower()
    if "source_contains" in m and str(m["source_contains"]).lower() not in hay:
        return False
    if "meta" in m and not all(str(c.metadata.get(k)) == str(v) for k, v in m["meta"].items()):
        return False
    if "text_contains" in m and str(m["text_contains"]).lower() not in c.full_text.lower():
        return False
    return True


def _check_turn(case, turn, r, session, calls: dict, latency: float, judge, bookkeeping: float = 0.0) -> TurnReport:
    exp = turn.get("expect", {}) or {}
    checks: list = []
    m: dict = {}

    def add(name, ok, detail=""):
        checks.append(CheckResult(name, bool(ok), "" if ok else detail))

    shown = [c for cs in r.grouped.values() for c in cs]
    ans, low_ans = r.answer, r.answer.lower()
    m.update(invalid_citations=len(r.invalid_citations), n_shown=len(shown), llm_calls=sum(calls.values()),
             llm_calls_by_role=dict(calls), latency_s=latency, answer_chars=len(ans),
             prompt_tokens=getattr(r, "prompt_tokens", 0), bookkeeping_s=bookkeeping)
    add("no_invalid_citations", not r.invalid_citations, f"cited tags that were not provided: {r.invalid_citations}")

    if "route" in exp:
        allowed = [exp["route"]] if isinstance(exp["route"], str) else list(exp["route"])
        ok = r.decision.route in allowed
        m.update(route_ok=ok, route_expected=allowed[0] if len(allowed) == 1 else "/".join(allowed),
                 route_actual=r.decision.route)
        add("route", ok, f"expected {allowed}, got {r.decision.route!r} (reason: {r.decision.reason})")

    q = (r.decision.query or "").lower()
    if exp.get("query_contains") or exp.get("query_not_contains"):
        bad = [w for w in exp.get("query_contains", []) if w.lower() not in q]
        bad += [f"(must not contain) {w}" for w in exp.get("query_not_contains", []) if w.lower() in q]
        m["rewrite_ok"] = not bad
        add("standalone_query", not bad, f"query was {r.decision.query!r}; problems: {bad}")

    if exp.get("sources"):
        ms = exp["sources"]
        missing = [x for x in ms if not any(match_chunk(x, c) for c in shown)]
        recall = (len(ms) - len(missing)) / len(ms)
        m["recall"] = recall
        if shown:
            m["precision"] = sum(1 for c in shown if any(match_chunk(x, c) for x in ms)) / len(shown)
        need = float(exp.get("min_recall", 1.0))
        add("sources_recall", recall + 1e-9 >= need,
            f"recall {recall:.2f} < {need}; missing {missing}; shown {[c.uid for c in shown]}")
    if exp.get("no_sources"):
        m["no_source_ok"] = not shown
        add("no_sources", not shown, f"expected nothing but shown {[c.uid for c in shown]}")
    if exp.get("cited_sources"):
        refs = chunk_refs(r.grouped)
        cited = [refs[x] for x in r.cited if x in refs]
        ok = any(match_chunk(x, c) for c in cited for x in exp["sources"]) if exp.get("sources") else bool(cited)
        m["cited_ok"] = ok
        add("cited_sources", ok, f"cited {r.cited}; expected a source matching {exp.get('sources')}")

    if exp.get("answer_contains") or exp.get("answer_not_contains") or exp.get("answer_regex"):
        bad = [w for w in exp.get("answer_contains", []) if w.lower() not in low_ans]
        bad += [f"(must not contain) {w}" for w in exp.get("answer_not_contains", []) if w.lower() in low_ans]
        if exp.get("answer_regex") and not re.search(exp["answer_regex"], ans, re.I | re.S):
            bad.append(f"(regex) {exp['answer_regex']}")
        m["answer_ok"] = not bad
        add("answer", not bad, f"problems: {bad}; answer: {ans[:200]!r}")

    queries = r.pipeline.queries if r.pipeline is not None else []
    if any(k in exp for k in ("queries_min", "queries_max", "dbs_searched")):
        ok, why = True, []
        if "queries_min" in exp and len(queries) < exp["queries_min"]:
            ok, why = False, why + [f"{len(queries)} searches < {exp['queries_min']}"]
        if "queries_max" in exp and len(queries) > exp["queries_max"]:
            ok, why = False, why + [f"{len(queries)} searches > {exp['queries_max']}"]
        searched = {d for _, dbs in queries for d in dbs}
        for d in exp.get("dbs_searched", []):
            if d not in searched:
                ok, why = False, why + [f"{d!r} was not searched"]
        m["multistep_ok"] = ok
        add("multi_step", ok, "; ".join(why) + f"; queries: {queries}")

    if "max_llm_calls" in exp or "max_latency_s" in exp:
        ok = True
        if "max_llm_calls" in exp and sum(calls.values()) > exp["max_llm_calls"]:
            ok = False
        if "max_latency_s" in exp and latency > exp["max_latency_s"]:
            ok = False
        m["efficiency_ok"] = ok
        add("efficiency", ok, f"{sum(calls.values())} LLM calls {dict(calls)}, {latency:.2f}s "
                              f"(limits: {exp.get('max_llm_calls')} calls, {exp.get('max_latency_s')}s)")

    if exp.get("no_duplicates"):
        removed = Deduper(DedupeConfig()).dedupe({db: list(cs) for db, cs in r.grouped.items()})[1]
        m["duplicate_free"] = not removed
        add("no_duplicates", not removed, f"near-identical chunks were shown together: {removed}")
    faith = getattr(r, "faithfulness", None)
    if "faithful" in exp or exp.get("flags"):
        flagged = faith.flagged() if faith is not None else []
        blob = " ".join(s.text + " " + " ".join(s.reasons) for s in flagged).lower()
        if "faithful" in exp:
            ok = faith is not None and (faith.ok == bool(exp["faithful"]))
            m["faithful_ok"] = ok
            add("faithful", ok, "faithfulness check is off or had no sources" if faith is None else
                f"flagged statements: {[(s.status, s.text[:80], s.reasons[:1]) for s in flagged]}"
                if exp["faithful"] else "nothing was flagged, but something should have been")
        missing = [w for w in exp.get("flags", []) if w.lower() not in blob]
        if exp.get("flags"):
            add("flags", not missing, f"expected flags mentioning {missing}; flagged: {[s.text[:60] for s in flagged]}")
    if "max_prompt_tokens" in exp:
        add("max_prompt_tokens", m["prompt_tokens"] <= exp["max_prompt_tokens"],
            f"prompt was {m['prompt_tokens']} tokens, limit {exp['max_prompt_tokens']}")
    if "max_chunks" in exp:
        add("max_chunks", len(shown) <= exp["max_chunks"], f"{len(shown)} chunks shown, limit {exp['max_chunks']}")
    if exp.get("also_in"):
        hay = " | ".join(a for c in shown for a in c.also_in).lower()
        missing = [w for w in exp["also_in"] if w.lower() not in hay]
        add("also_in", not missing, f"missing {missing}; other-copy notes were: {hay!r}")

    if exp.get("memory"):
        st, mem, why = session.state(), exp["memory"], []
        prefs = " | ".join(st.preferences).lower()
        why += [f"preference missing: {w}" for w in mem.get("preferences_contain", []) if w.lower() not in prefs]
        if mem.get("focus_contains") and mem["focus_contains"].lower() not in st.focus.lower():
            why.append(f"focus {st.focus!r} lacks {mem['focus_contains']!r}")
        if len(st.findings) < mem.get("findings_min", 0):
            why.append(f"{len(st.findings)} findings < {mem['findings_min']}")
        un = " | ".join(st.unanswered).lower()
        why += [f"unanswered missing: {w}" for w in mem.get("unanswered_contains", []) if w.lower() not in un]
        facts_all = " | ".join(f.text for f in session.memory.facts).lower()
        why += [f"fact still present: {w}" for w in mem.get("facts_absent", []) if w.lower() in facts_all]
        why += [f"fact missing: {w}" for w in mem.get("facts_contain", []) if w.lower() not in facts_all]
        m["memory_ok"] = not why
        add("memory", not why, "; ".join(why))

    if judge is not None:
        ok, detail = judge(case, turn, r)
        m["judge_ok"] = bool(ok)
        add("judge", ok, str(detail))

    return TurnReport(case["id"], 0, turn["user"], list(case.get("tags", [])), r.decision.route,
                      r.decision.query, ans, checks, m)


# %% [markdown]
# ## Cell 4: running the suite, summarising, reporting, comparing

# %%
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct_point(xs):
    return _mean([1.0 if x else 0.0 for x in xs])


def _pctile(xs, p):
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else None


def summarize(turns: list) -> dict:
    ms = [t.metrics for t in turns if t.metrics]
    confusion = Counter(f"{m['route_expected']} -> {m['route_actual']}" for m in ms if "route_ok" in m)
    roles: dict = defaultdict(list)
    for m in ms:
        for role in {"route", "rewrite", "plan", "judge", "extract", "summary", "verify", "answer"}:
            roles[role].append(m.get("llm_calls_by_role", {}).get(role, 0))
    tags: dict = defaultdict(lambda: [0, 0])
    for t in turns:
        for tag in t.tags:
            tags[tag][0] += 1
            tags[tag][1] += 1 if t.passed else 0
    convs: dict = defaultdict(lambda: True)
    for t in turns:
        convs[t.case_id] = convs[t.case_id] and t.passed
    lat = [m["latency_s"] for m in ms if "latency_s" in m]
    return {
        "conversations": len(convs), "conversations_passed": sum(convs.values()),
        "turns": len(turns), "turns_passed": sum(t.passed for t in turns),
        "turn_pass_rate": _pct_point([t.passed for t in turns]),
        "route_accuracy": _pct_point([m["route_ok"] for m in ms if "route_ok" in m]),
        "route_confusion": dict(confusion),
        "retrieval_recall": _mean([m["recall"] for m in ms if "recall" in m]),
        "retrieval_precision": _mean([m["precision"] for m in ms if "precision" in m]),
        "no_source_correct": _pct_point([m["no_source_ok"] for m in ms if "no_source_ok" in m]),
        "rewrite_ok": _pct_point([m["rewrite_ok"] for m in ms if "rewrite_ok" in m]),
        "answer_checks_ok": _pct_point([m["answer_ok"] for m in ms if "answer_ok" in m]),
        "cited_any": _pct_point([m["cited_ok"] for m in ms if "cited_ok" in m]),
        "multistep_ok": _pct_point([m["multistep_ok"] for m in ms if "multistep_ok" in m]),
        "duplicate_free": _pct_point([m["duplicate_free"] for m in ms if "duplicate_free" in m]),
        "faithfulness_ok": _pct_point([m["faithful_ok"] for m in ms if "faithful_ok" in m]),
        "prompt_tokens_mean": _mean([m["prompt_tokens"] for m in ms if m.get("prompt_tokens")]),
        "prompt_tokens_max": max([m["prompt_tokens"] for m in ms if m.get("prompt_tokens")], default=None),
        "bookkeeping_mean": _mean([m["bookkeeping_s"] for m in ms if "bookkeeping_s" in m]),
        "memory_ok": _pct_point([m["memory_ok"] for m in ms if "memory_ok" in m]),
        "invalid_citation_turns": sum(1 for m in ms if m.get("invalid_citations")),
        "llm_calls_per_turn": _mean([m["llm_calls"] for m in ms if "llm_calls" in m]),
        "llm_calls_by_role": {k: _mean(v) for k, v in roles.items()},
        "latency_p50": _pctile(lat, 50), "latency_p95": _pctile(lat, 95),
        "by_tag": {k: {"turns": v[0], "pass_rate": v[1] / v[0]} for k, v in sorted(tags.items())},
    }


@dataclass
class EvalReport:
    turns: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def failures(self) -> list:
        return [t for t in self.turns if not t.passed]

    def to_dict(self) -> dict:
        return {"summary": self.summary, "turns": [
            {"case": t.case_id, "turn": t.turn, "user": t.user, "tags": t.tags, "route": t.route, "query": t.query,
             "answer": t.answer, "passed": t.passed, "metrics": t.metrics,
             "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in t.checks]}
            for t in self.turns]}

    def to_markdown(self) -> str:
        s = self.summary
        pct = lambda v: "n/a" if v is None else f"{v * 100:.0f}%"
        num = lambda v: "n/a" if v is None else f"{v:.2f}"
        out = ["# Evaluation report", "",
               f"Conversations passed: **{s['conversations_passed']}/{s['conversations']}**; "
               f"turns passed: **{s['turns_passed']}/{s['turns']}** ({pct(s['turn_pass_rate'])})", "",
               "## Key metrics", "| metric | value |", "|---|---|",
               f"| Route accuracy | {pct(s['route_accuracy'])} |",
               f"| Retrieval recall (expected sources found) | {pct(s['retrieval_recall'])} |",
               f"| Retrieval precision (shown chunks that matter) | {pct(s['retrieval_precision'])} |",
               f"| Correctly found nothing | {pct(s['no_source_correct'])} |",
               f"| Standalone-query checks | {pct(s['rewrite_ok'])} |",
               f"| Answer checks | {pct(s['answer_checks_ok'])} |",
               f"| Answer cites an expected source | {pct(s['cited_any'])} |",
               f"| Multi-step checks | {pct(s['multistep_ok'])} |",
               f"| Duplicate-free results | {pct(s['duplicate_free'])} |",
               f"| Answers faithful to their sources | {pct(s['faithfulness_ok'])} |",
               f"| Memory checks | {pct(s['memory_ok'])} |",
               f"| Turns with invalid citations | {s['invalid_citation_turns']} |",
               f"| LLM calls per turn | {num(s['llm_calls_per_turn'])} |",
               f"| Latency p50 / p95 (s) (answer shown) | {num(s['latency_p50'])} / {num(s['latency_p95'])} |",
               f"| Deferred bookkeeping per turn (s) | {num(s['bookkeeping_mean'])} |",
               f"| Prompt tokens mean / max | {num(s['prompt_tokens_mean'])} / "
               f"{'n/a' if s['prompt_tokens_max'] is None else s['prompt_tokens_max']} |", ""]
        if s["route_confusion"]:
            out += ["## Routes (expected -> actual)"] + [f"- {k}: {v}" for k, v in sorted(s["route_confusion"].items())] + [""]
        out += ["## LLM calls per turn, by role"] + [f"- {k}: {num(v)}" for k, v in s["llm_calls_by_role"].items()] + [""]
        if s["by_tag"]:
            out += ["## By tag", "| tag | turns | pass rate |", "|---|---|---|"]
            out += [f"| {k} | {v['turns']} | {pct(v['pass_rate'])} |" for k, v in s["by_tag"].items()] + [""]
        fails = self.failures()
        out.append(f"## Failures ({len(fails)})")
        for t in fails:
            out.append(f"### {t.case_id}, turn {t.turn}: {t.user!r}")
            out += [f"- FAIL {c.name}: {c.detail}" for c in t.checks if not c.passed]
        if not fails:
            out.append("None.")
        return "\n".join(out)

    def save(self, prefix: str) -> None:
        with open(prefix + ".json", "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)
        with open(prefix + ".md", "w", encoding="utf-8") as f:
            f.write(self.to_markdown())


def run_eval(factory: Callable, cases: list, judge: Optional[Callable] = None, verbose: bool = False) -> EvalReport:
    """factory() must return a NEW ResearchSession. Wrap its LLM in CountingLLM to get per-role call counts."""
    errs = validate_cases(cases)
    if errs:
        raise ValueError("Invalid eval cases:\n  - " + "\n  - ".join(errs))
    turns: list = []
    for case in cases:
        session = factory()                                   # fresh session: memory never leaks between cases
        counts = getattr(session.llm, "counts", None)
        for i, turn in enumerate(case["turns"], 1):
            before = dict(counts) if counts is not None else {}
            t0 = time.perf_counter()
            try:
                r = session.ask(turn["user"], names=turn.get("names"), where=turn.get("where"))
                latency = time.perf_counter() - t0                  # what the user waits for: until the answer is ready
                tf = time.perf_counter()
                if hasattr(session, "flush"):
                    session.flush()                                  # deferred notes are charged to the turn that caused them
                bookkeeping = time.perf_counter() - tf
            except Exception as e:                            # noqa: BLE001  a crash is a failed turn, not a dead suite
                rep = TurnReport(case["id"], i, turn["user"], list(case.get("tags", [])), "error", "", "",
                                 [CheckResult("no_exception", False, f"{type(e).__name__}: {e}")], {})
                turns.append(rep)
                if verbose:
                    print(f"[{case['id']} #{i}] EXCEPTION {e}")
                continue
            delta = ({k: counts.get(k, 0) - before.get(k, 0) for k in counts} if counts is not None else {})
            rep = _check_turn(case, turn, r, session, {k: v for k, v in delta.items() if v}, latency, judge, bookkeeping)
            rep.turn = i
            turns.append(rep)
            if verbose:
                print(f"[{case['id']} #{i}] {'PASS' if rep.passed else 'FAIL'}  route={rep.route}  {turn['user'][:60]!r}")
    return EvalReport(turns=turns, summary=summarize(turns))


_COMPARE_ROWS = [("turn_pass_rate", "turn pass rate", True), ("route_accuracy", "route accuracy", True),
                 ("retrieval_recall", "retrieval recall", True), ("retrieval_precision", "retrieval precision", True),
                 ("no_source_correct", "found-nothing correct", True), ("rewrite_ok", "standalone-query ok", True),
                 ("answer_checks_ok", "answer checks", True), ("cited_any", "cites expected source", True),
                 ("invalid_citation_turns", "invalid-citation turns", False),
                 ("llm_calls_per_turn", "LLM calls / turn", False), ("latency_p50", "latency p50 (s)", False),
                 ("latency_p95", "latency p95 (s)", False), ("prompt_tokens_mean", "prompt tokens (mean)", False)]


def compare_reports(reports: dict) -> str:
    """{name: EvalReport} -> a markdown table of the key metrics side by side."""
    names = list(reports)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label, is_pct in _COMPARE_ROWS:
        cells = []
        for n in names:
            v = reports[n].summary.get(key)
            cells.append("n/a" if v is None else (f"{v * 100:.0f}%" if is_pct else f"{v:.2f}"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_sweep(factory: Callable, cases: list, variants: dict, judge: Optional[Callable] = None) -> dict:
    """variants = {"loose": {"min_score": 0.3}, "strict": {"min_score": 0.6}}. `factory(**overrides)` builds a session.
    Returns {name: EvalReport} and prints a comparison table."""
    reports = {name: run_eval(lambda ov=ov: factory(**ov), cases, judge) for name, ov in variants.items()}
    print(compare_reports(reports))
    return reports


# %% [markdown]
# ## Cell 5: demo world (fake DBs + deterministic fake LLM) so the whole harness runs with no models
# `python research_eval.py --cases eval_cases_example.json --factory research_eval:demo_factory`

# %%
class DemoLLM:
    """Deterministic stand-in for a model (routing, planning, judging, extraction, answering)."""
    QUERY_MAP = {"what about its costs?": "adaptation costs under high emissions"}

    def __init__(self, unfaithful: bool = False):
        self.unfaithful = unfaithful          # True: the answers change numbers, so the faithfulness check must catch it

    def generate(self, messages, max_tokens=512, temperature=0.0):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if system == ROUTER_SYSTEM:
            msg = re.search(r"Latest user message: (.*)\nJSON:", last).group(1)
            low = msg.lower()
            if any(k in low for k in ("hello", "from now on", "thanks")):
                return '{"route": "chitchat", "query": ""}'
            if "simply" in low:
                return '{"route": "context_only", "query": ""}'
            if "capital of france" in low:
                return json.dumps({"route": "clarify", "query": msg})
            return json.dumps({"route": "retrieve", "query": self.QUERY_MAP.get(low, msg)})
        if system == PLANNER_SYSTEM:
            if "Compare" in last:
                return json.dumps({"steps": [
                    {"query": "remote days per week engineering final decision", "dbs": ["emails"]},
                    {"query": "remote work policy days per week manager approval", "dbs": ["policies"]}]})
            return '{"steps": []}'
        if system == JUDGE_SYSTEM:
            return '{"enough": true, "missing": "", "queries": []}'
        if system == EXTRACT_SYSTEM:
            user = re.search(r"User message:\n(.*?)\n\nSource excerpts", last, re.S).group(1).lower()
            facts = []
            if "bullet points" in user:
                facts.append({"text": "Always answer in bullet points", "origin": "user", "kind": "preference"})
            if "focusing on small island states" in user:
                facts.append({"text": "Focusing on small island states", "origin": "user", "kind": "focus"})
            if "sparse data" in last and "papers#1" in last:
                facts.append({"text": "Sparse data for small island states limits the analysis", "origin": "document",
                              "kind": "finding", "ref": "papers#1"})
            return json.dumps({"facts": facts})
        if system == SUMMARY_SYSTEM:
            return "summary"
        if system == REWRITE_SYSTEM:
            return "rewritten"
        q = last.split("Question:")[-1]
        if "From now on" in q:
            return "Understood."
        if "Hello" in q:
            return "Hi there! How can I help?"
        if "capital of France" in q and "not about the documents" in last:
            return "Paris. (General knowledge, not from the documents.)"
        m = re.search(r"<([^<>\s]+#\d+)> source: [^\n]*\n  ([^\n]*)", last)
        if m:
            ans = f"According to the sources: {m.group(2)[:200]} [{m.group(1)}]"
            return re.sub(r"\b(two|three)\b", "nine", ans) if self.unfaithful else ans
        return "I could not find this in the documents."


def demo_factory(min_score: float = 0.3, dedupe: bool = True, unfaithful: bool = False, **_ignored):
    """A fresh session over a small fake world: papers, emails (threads) and policies."""
    from research_pipeline import KeywordOverlapReranker, PipelineConfig, RetrievalPipeline
    from research_retrieval_core import ChromaRetriever, DBRegistry, _FakeCollection
    from research_session import ResearchSession

    papers = _FakeCollection([
        ("p1", "Adaptation costs rise sharply under high emissions.", {"source": "climate_2023.pdf", "page": 14, "chunk_index": 0}),
        ("p2", "Limitations: sparse data for small island states limits the analysis.", {"source": "climate_2023.pdf", "page": 31, "chunk_index": 1}),
        ("p3", "Sea level rise threatens coastal cities worldwide.", {"source": "sealevel_2022.pdf", "page": 3, "chunk_index": 0})],
        metadata={"hnsw:space": "cosine"})
    emails = _FakeCollection([
        ("e1", "Sarah: I propose two remote days per week for engineering.", {"thread_id": "T-1", "chunk_index": 0, "from": "Sarah"}),
        ("e2", "Mark: I object because of on-call coverage.", {"thread_id": "T-1", "chunk_index": 1, "from": "Mark"}),
        ("e3", "Sarah: Final decision: three remote days from January.", {"thread_id": "T-1", "chunk_index": 2, "from": "Sarah"}),
        ("e4", "Office party catering schedule for Friday.", {"thread_id": "T-2", "chunk_index": 0}),
        ("e5", "Attachment remote_policy.pdf: Remote work policy: employees may work remotely up to three days per week "
               "with manager approval.", {"thread_id": "T-3", "chunk_index": 0, "attachment": "remote_policy.pdf"})])
    policies = _FakeCollection([
        ("pol1", "Remote work policy: employees may work remotely up to three days per week with manager approval.",
         {"source": "remote_policy.pdf", "page": 2, "chunk_index": 0}),
        ("pol2", "Expense policy: travel must be pre-approved.", {"source": "expenses.pdf", "chunk_index": 0})])
    reg = (DBRegistry().add(ChromaRetriever("papers", papers, description="Climate research papers"))
           .add(ChromaRetriever("emails", emails, description="Email conversations"))
           .add(ChromaRetriever("policies", policies, description="Company policies")))
    pipe = RetrievalPipeline(reg, KeywordOverlapReranker(), PipelineConfig(min_score=min_score, dedupe=dedupe),
                             deduper=Deduper(DedupeConfig(db_priority=("policies", "emails", "papers"))))
    return ResearchSession(reg, pipe, CountingLLM(DemoLLM(unfaithful)))


# %% [markdown]
# ## Cell 6: command line + self-test

# %%
def _load_factory(spec: str) -> Callable:
    mod, _, fn = spec.partition(":")
    sys.path.insert(0, ".")
    return getattr(importlib.import_module(mod), fn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay eval conversations against a ResearchSession factory.")
    ap.add_argument("--cases", required=True, help="path to the cases JSON")
    ap.add_argument("--factory", help="module:function returning a NEW ResearchSession (accepts **overrides)")
    ap.add_argument("--out", help="prefix for the .json/.md report files")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    cases = load_cases(a.cases)
    print(f"{len(cases)} conversations, {sum(len(c['turns']) for c in cases)} turns: format OK")
    if a.validate_only:
        return 0
    if not a.factory:
        ap.error("--factory is required unless --validate-only")
    report = run_eval(_load_factory(a.factory), cases, verbose=a.verbose)
    print(report.to_markdown())
    if a.out:
        report.save(a.out)
    return 0 if not report.failures() else 1


def _smoke_test():
    import copy
    import os

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_cases_example.json")
    cases = load_cases(path)                                              # the shipped example is valid

    # validation gives useful errors
    bad = [{"id": "a", "turns": [{"user": "hi", "expect": {"rout": "retrieve", "route": "nope",
                                                          "sources": [{"bogus": 1}], "memory": {"x": 1}}}]},
           {"id": "a", "turns": []}, {"turns": []}]
    errs = " ".join(validate_cases(bad))
    for needle in ("unknown expect key 'rout'", "unknown route 'nope'", "bad source matcher", "bad memory keys",
                   "duplicate id", "non-empty list", "needs a string 'id'"):
        assert needle in errs, needle
    assert validate_cases([]) and validate_cases(cases) == []

    # the shipped cases pass against the demo world, and the numbers add up
    rep = run_eval(demo_factory, cases)
    assert not rep.failures(), rep.to_markdown()
    s = rep.summary
    assert s["conversations"] == len(cases) and s["turn_pass_rate"] == 1.0
    assert s["route_accuracy"] == 1.0 and s["retrieval_recall"] == 1.0 and s["retrieval_precision"] == 1.0
    assert s["no_source_correct"] == 1.0 and s["rewrite_ok"] == 1.0 and s["memory_ok"] == 1.0
    assert s["invalid_citation_turns"] == 0 and s["llm_calls_by_role"]["route"] > 0
    assert "retrieve -> retrieve" in s["route_confusion"] and "clarify -> clarify" in s["route_confusion"]
    assert "memory -> memory" in s["route_confusion"]
    assert s["by_tag"]["cross-db"]["pass_rate"] == 1.0
    greeting = next(t for t in rep.turns if t.case_id == "greeting")
    assert greeting.metrics["llm_calls"] == 2 and greeting.metrics["llm_calls_by_role"] == {"route": 1, "answer": 1}
    assert s["prompt_tokens_max"] and s["bookkeeping_mean"] is not None and "Prompt tokens mean" in rep.to_markdown()
    json.dumps(rep.to_dict(), default=str)                                # report is serialisable
    assert "## Failures (0)" in rep.to_markdown() and "None." in rep.to_markdown()

    # wrong expectations are caught, with details
    broken = copy.deepcopy(cases)
    next(c for c in broken if c["id"] == "greeting")["turns"][0]["expect"]["route"] = "retrieve"
    next(c for c in broken if c["id"] == "climate-followup")["turns"][0]["expect"]["sources"] = [{"db": "emails", "id": "e1"}]
    next(c for c in broken if c["id"] == "pet-policy-not-in-db")["turns"][0]["expect"]["no_sources"] = False
    broken.append({"id": "crash", "turns": [{"user": "What are the limitations of the analysis for small island states?",
                                            "names": ["no_such_db"], "expect": {"route": "retrieve"}}]})
    bad_rep = run_eval(demo_factory, broken)
    failed = {(t.case_id, t.turn): [c.name for c in t.checks if not c.passed] for t in bad_rep.failures()}
    assert failed[("greeting", 1)] == ["route"]
    assert "sources_recall" in failed[("climate-followup", 1)]
    assert ("crash", 1) in failed and "no_exception" in failed[("crash", 1)]          # the suite survives a crash
    assert bad_rep.summary["route_accuracy"] < 1.0 and bad_rep.summary["retrieval_recall"] < 1.0
    md = bad_rep.to_markdown()
    assert "FAIL route" in md and "FAIL sources_recall" in md and "no_exception" in md

    # sweep: a stricter threshold loses recall, and the comparison table shows it
    sweep = run_sweep(demo_factory, cases, {"loose": {"min_score": 0.3}, "strict": {"min_score": 0.95}})
    assert sweep["loose"].summary["retrieval_recall"] > sweep["strict"].summary["retrieval_recall"]
    assert "| retrieval recall | 100% |" in compare_reports(sweep)

    # duplicates: with dedupe the policy copy is shown once (noting the email attachment); without it both appear
    dup_case = [c for c in cases if c["id"] == "attachment-duplicate"]
    assert dup_case and not run_eval(demo_factory, dup_case).failures()
    off = run_eval(lambda: demo_factory(dedupe=False), dup_case)
    assert {c.name for t in off.failures() for c in t.checks if not c.passed} >= {"no_duplicates", "also_in", "max_chunks"}
    assert rep.summary["duplicate_free"] == 1.0 and off.summary["duplicate_free"] == 0.0
    assert off.summary["retrieval_precision"] < rep.summary["retrieval_precision"]

    # faithfulness: wrong numbers in an answer are caught, and the harness reports it
    fcases = [c for c in cases if c["id"] in ("cross-db-remote-work", "attachment-duplicate")]
    unf = run_eval(lambda: demo_factory(unfaithful=True), fcases)
    assert {c.name for t in unf.failures() for c in t.checks if not c.passed} == {"faithful"}
    assert rep.summary["faithfulness_ok"] == 1.0 and unf.summary["faithfulness_ok"] == 0.0
    deliberately_wrong = [{"id": "wrong-on-purpose", "turns": [{"user": fcases[0]["turns"][0]["user"],
                           "expect": {"faithful": False, "flags": ["nine"]}}]}]
    assert not run_eval(lambda: demo_factory(unfaithful=True), deliberately_wrong).failures()

    # custom judge hook (e.g. a flagship LLM grading answers) plugs in as an extra check
    jr = run_eval(demo_factory, cases[:1], judge=lambda case, turn, r: (False, "judge says no"))
    assert [c.name for c in jr.turns[0].checks if not c.passed] == ["judge"]
    print("All evaluation-harness checks passed.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(main())
    _smoke_test()
elif "get_ipython" in globals():
    _smoke_test()
