# %% [markdown]
# # Multi-DB research chat: faithfulness check (step 11)
# After an answer is written, check that each statement is actually SUPPORTED by the source it cites, not
# just that the cited tag exists. A model can cite a real chunk and still change a number, drop a condition
# ("up to three days" -> "three days"), swap a name, or attach a true statement to the wrong source.
#   Pass 1 (always, free, no model): numbers (incl. number words), names, quotations, content-word overlap,
#     dropped qualifiers ("up to", "only", "except"...), and whether a DIFFERENT shown chunk supports the
#     statement (misattribution). Uncited statements are checked against all shown chunks.
#   Pass 2 (optional, one batched LLM call per 6 statements): a model re-judges only the statements pass 1 flagged
#     or was unsure about, which also overturns false alarms.
# Statuses: supported | uncertain (pass 1 unsure, not shown to the user) | partial | unsupported | misattributed.
# Needs research_retrieval_core.py and research_llm.py in the same folder.

# %%
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from research_llm import LLM, generate_json
from research_retrieval_core import Chunk

log = logging.getLogger("research_faith")


# %% [markdown]
# ## Cell 1: splitting an answer into statements, and the text features that are compared

# %%
_TAG_RE = re.compile(r"\[([^\[\]]*#\d[^\[\]]*)\]")
_ABBREV = ("e.g.", "i.e.", "vs.", "etc.", "dr.", "mr.", "mrs.", "ms.", "no.", "fig.", "approx.")
_SKIP_RE = re.compile(r"(could not find|couldn't find|can't find|not in the documents|no relevant|does not contain|"
                      r"do not contain|not from the documents|general knowledge|not found in)", re.I)


def split_statements(answer: str) -> list:
    """[(text without citation tags, [tags])]. Bullets and numbered lines are statements; a sentence that is only
    a citation tag is attached to the statement before it."""
    pieces: list = []
    for para in re.split(r"\n+", answer):
        para = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", para).strip()
        if not para:
            continue
        merged: list = []
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[\"“(])", para):
            if merged and merged[-1].lower().endswith(_ABBREV):
                merged[-1] += " " + part
            else:
                merged.append(part)
        pieces += merged
    out: list = []
    for piece in pieces:
        tags: list = []
        for grp in _TAG_RE.findall(piece):
            tags += [t.strip() for t in re.split(r"[;,]", grp) if re.fullmatch(r".+#\d+", t.strip())]
        text = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s+", " ", _TAG_RE.sub("", piece))).strip(" ,;")
        if not text.strip(" .!?"):
            if tags and out:
                out[-1][1].extend(tags)
            continue
        out.append([text, tags])
    return [(t, g) for t, g in out]


_NUM_WORDS = {w: float(n) for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({"thirty": 30.0, "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0,
                   "ninety": 90.0, "hundred": 100.0, "thousand": 1000.0, "million": 1e6})
_NUM_WORDS.pop("one")                      # "one" is mostly a pronoun ("one of the policies"), not a quantity
_NUM_WORDS.pop("zero")
_DIGITS = re.compile(r"(?<![A-Za-z0-9])(\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9])")   # not Q3, v2, 3rd
_NUMWORD_RE = re.compile(r"\b(" + "|".join(_NUM_WORDS) + r")\b", re.I)


def numbers_in(text: str) -> set:
    """Numbers as normalised strings, from digits ('1,000', '20%') and number words ('three')."""
    out = set()
    for m in _DIGITS.findall(text):
        try:
            out.add("%g" % float(m.replace(",", "")))
        except ValueError:
            pass
    out |= {"%g" % _NUM_WORDS[w.lower()] for w in _NUMWORD_RE.findall(text)}
    return out


_STOP = set("""the and for are was were with that this from you your has have had not but all can will its their they them
about into than then what which who how why please may might also very more most some any each both such just only
been being there here when where while would could should must shall does did doing done our out off per via
according based sources source mentioned stated says say said shows show indicates indicate appears appear
document documents database databases""".split())


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def content_words(text: str) -> set:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) >= 3 and t not in _STOP and not t.isdigit() and t not in _NUM_WORDS}


_NAME_SKIP = {"I", "The", "A", "An", "It", "This", "That", "These", "Those", "According", "However", "Also",
              "Note", "Yes", "No", "In", "On", "At", "For", "If", "But", "And", "Or", "When", "While", "Because",
              "Since", "Both", "Each", "All", "Some", "There", "Here", "They", "We", "He", "She", "You"}


def names_in(text: str) -> list:
    """Capitalised words that are not at the start of a clause: likely people, products, acronyms."""
    out = []
    for m in re.finditer(r"\b([A-Z][a-z]+|[A-Z]{2,}|[A-Z]\d+)\b", text):
        prefix = text[: m.start()].rstrip()
        if not prefix or prefix[-1] in ':-—¶•("“\'' or m.group(1) in _NAME_SKIP:
            continue
        out.append(m.group(1))
    return out


_QUALIFIERS = {
    "an upper limit": ("up to", "at most", "no more than", "maximum", "max", "limit", "cap", "not exceed"),
    "a lower limit": ("at least", "no less than", "minimum", "min"),
    "'only'": ("only", "solely", "just"),
    "an exception": ("except", "unless", "excluding", "other than"),
    "a negation": ("not", "never", "cannot", "can't", "must not"),
}


def _has_any(text: str, phrases) -> bool:
    return any(re.search(r"\b" + re.escape(p) + r"\b", text, re.I) for p in phrases)


# %% [markdown]
# ## Cell 2: the checker

# %%
FAITH_SYSTEM = """You verify statements against the source passages they cite.
For each numbered statement decide:
- "supported": the passage clearly says it (a paraphrase is fine).
- "partial": the passage supports only part of it, or drops a qualifier or condition (for example "up to", "only", "unless").
- "unsupported": the passage does not say it, or contradicts it (a different number, name or condition).
Judge ONLY from the passage text shown. Do not use outside knowledge.
Reply with ONLY JSON: {"results": [{"id": 1, "verdict": "supported", "reason": "short reason"}]}"""

FLAGGED = ("unsupported", "misattributed", "partial")


@dataclass
class FaithfulnessConfig:
    mode: str = "lexical"              # "off" | "lexical" (free) | "llm" (lexical + a model re-judges the flagged ones)
    min_support: float = 0.6           # content-word overlap at or above this = supported
    low_support: float = 0.35          # below this = unsupported; in between = uncertain
    min_content_words: int = 4         # shorter statements are judged on numbers / names / quotes only
    strict_numbers: bool = True        # a number in the statement that is not in the sources = unsupported
    check_uncited: bool = True         # statements without a citation are checked against all shown sources
    show_uncertain: bool = False       # also list "uncertain" statements in the user-facing warning
    llm_batch: int = 6                 # statements per model call
    max_passage_chars: int = 700
    max_warnings: int = 5


@dataclass
class Statement:
    text: str
    tags: list
    status: str
    reasons: list = field(default_factory=list)
    support: Optional[float] = None
    suggest: list = field(default_factory=list)    # other shown sources that DO support it (misattribution)
    checked_by: str = "lexical"


@dataclass
class FaithfulnessReport:
    statements: list = field(default_factory=list)
    skipped: int = 0
    llm_calls: int = 0
    elapsed_s: float = 0.0
    show_uncertain: bool = False

    def flagged(self) -> list:
        wanted = FLAGGED + (("uncertain",) if self.show_uncertain else ())
        return [s for s in self.statements if s.status in wanted]

    @property
    def ok(self) -> bool:
        return not [s for s in self.statements if s.status in FLAGGED]

    def counts(self) -> dict:
        out: dict = {}
        for s in self.statements:
            out[s.status] = out.get(s.status, 0) + 1
        return out

    def to_text(self, max_items: int = 5) -> str:
        items = self.flagged()
        if not items:
            return ""
        lines = ["⚠ These statements may not match their cited sources:"]
        for s in items[:max_items]:
            txt = s.text if len(s.text) <= 140 else s.text[:137] + "..."
            tags = f" [{', '.join(s.tags)}]" if s.tags else " (no citation)"
            line = f'- "{txt}"{tags}: ' + "; ".join(s.reasons[:2])
            if s.suggest:
                line += f". Better match: [{', '.join(s.suggest[:2])}]"
            lines.append(line)
        if len(items) > max_items:
            lines.append(f"- ...and {len(items) - max_items} more")
        return "\n".join(lines)


class FaithfulnessChecker:
    def __init__(self, config: Optional[FaithfulnessConfig] = None, llm: Optional[LLM] = None):
        self.cfg = config or FaithfulnessConfig()
        self.llm = llm

    # -- pass 1 -----------------------------------------------------------------------------
    @staticmethod
    def _trivial(text: str) -> bool:
        return (len(text.split()) < 4 or text.rstrip().endswith("?") or bool(_SKIP_RE.search(text))
                or text.rstrip().endswith(":"))

    def _assess(self, text: str, passages: list, q_nums: set):
        """-> (status, reasons, support). `passages` are the texts the statement is compared with."""
        cfg, reasons, sev = self.cfg, [], 0
        joined = " ".join(passages)
        missing = numbers_in(text) - numbers_in(joined) - q_nums
        if missing:
            reasons.append(f"number(s) {sorted(missing, key=float)} not in the cited text")
            sev = 2 if cfg.strict_numbers else 1
        words = set(re.findall(r"[a-z0-9]+", joined.lower()))
        absent = [n for n in names_in(text) if n.lower() not in words and n.lower().rstrip("s") not in words]
        if absent:
            reasons.append(f"name(s) {absent} not in the cited text")
            sev = 2
        norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()
        for q in re.findall(r"[\"“]([^\"”]{12,})[\"”]", text):
            if norm(q) not in norm(joined):
                reasons.append(f"quotation {q[:40]!r} is not in the cited text")
                sev = 2
        toks = content_words(text)
        support = None
        if len(toks) >= cfg.min_content_words:
            support = len(toks & content_words(joined)) / len(toks)
            if support < cfg.low_support:
                reasons.append(f"only {support:.0%} of its wording appears in the cited text")
                sev = 2
            elif support < cfg.min_support:
                reasons.append(f"only {support:.0%} of its wording appears in the cited text")
                sev = max(sev, 1)
        if sev == 0:                                         # numbers match: did it drop a qualifier from that sentence?
            nums = numbers_in(text)
            if nums:
                for sent in re.split(r"(?<=[.;!?])\s+|\n", joined):
                    if nums & numbers_in(sent):
                        for what, phrases in _QUALIFIERS.items():
                            if _has_any(sent, phrases) and not _has_any(text, phrases):
                                return "partial", [f"the source states {what} that the statement leaves out"], support
        return ("supported", "uncertain", "unsupported")[sev], reasons, support

    # -- main ---------------------------------------------------------------------------------
    def check(self, answer: str, refs: dict, question: str = "") -> FaithfulnessReport:
        """refs = {'papers#1': Chunk, ...} as shown to the model. Returns a report (never raises)."""
        cfg, t0 = self.cfg, time.perf_counter()
        rep = FaithfulnessReport(show_uncertain=cfg.show_uncertain)
        if cfg.mode == "off" or not refs:
            return rep
        q_nums = numbers_in(question)
        texts = {tag: c.full_text for tag, c in refs.items()}
        for text, tags in split_statements(answer):
            if self._trivial(text):
                rep.skipped += 1
                continue
            cited = [t for t in tags if t in texts]
            if cited:
                passages = [texts[t] for t in cited]
            elif cfg.check_uncited:
                passages = list(texts.values())
            else:
                rep.skipped += 1
                continue
            status, reasons, support = self._assess(text, passages, q_nums)
            if not cited and status in ("unsupported", "uncertain"):
                reasons.append("no citation, and not found in any shown source")
            suggest: list = []
            if cited and status in ("uncertain", "unsupported"):
                for tag, ptxt in texts.items():
                    if tag not in cited and self._assess(text, [ptxt], q_nums)[0] == "supported":
                        suggest.append(tag)
                if suggest and status == "unsupported":
                    status = "misattributed"
            rep.statements.append(Statement(text, cited or tags, status, reasons, support, suggest))
        if cfg.mode == "llm" and self.llm is not None:
            self._llm_pass(rep, texts)
        rep.elapsed_s = time.perf_counter() - t0
        return rep

    # -- pass 2 ------------------------------------------------------------------------------
    def _llm_pass(self, rep: FaithfulnessReport, texts: dict) -> None:
        cfg = self.cfg
        todo = [s for s in rep.statements if s.status != "supported"]
        for i in range(0, len(todo), cfg.llm_batch):
            batch = todo[i:i + cfg.llm_batch]
            blocks = []
            for n, s in enumerate(batch, 1):
                tags = s.tags or sorted(texts, key=lambda t: -len(content_words(s.text) & content_words(texts[t])))[:2]
                passages = "\n".join(f"[{t}] {' '.join(texts[t].split())[:cfg.max_passage_chars]}" for t in tags if t in texts)
                blocks.append(f"Statement {n}: {s.text}\nCited passage(s):\n{passages}")
            try:
                obj = generate_json(self.llm, [{"role": "system", "content": FAITH_SYSTEM},
                                               {"role": "user", "content": "\n\n".join(blocks) + "\n\nJSON:"}],
                                    required_keys=("results",), retries=1, max_tokens=60 * len(batch) + 100)
                rep.llm_calls += 1
            except Exception as e:                                     # noqa: BLE001
                rep.llm_calls += 1
                log.warning("Faithfulness model pass failed: %s", e)
                continue
            for res in obj.get("results") or []:
                try:
                    s = batch[int(res["id"]) - 1]
                    verdict = {"supported": "supported", "partial": "partial", "unsupported": "unsupported",
                               "not_supported": "unsupported"}[str(res["verdict"]).strip().lower()]
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                if verdict == "unsupported" and s.suggest:
                    verdict = "misattributed"
                s.status, s.checked_by = verdict, "llm"
                reason = str(res.get("reason", "")).strip()[:160]
                s.reasons = [f"model check: {reason}" if reason else "model check"]


# %% [markdown]
# ## Offline smoke test

# %%
def _smoke_test():
    from research_llm import _ScriptedLLM

    # ---- splitting ----
    st = split_statements("Remote work is allowed, e.g. three days per week. It needs approval [policies#1].\n"
                          "- Costs rise sharply. [papers#1]\n- Budget grew [a#1, b#2] and shrank [c#3].\nHello there?")
    assert st[0] == ("Remote work is allowed, e.g. three days per week.", [])
    assert st[1] == ("It needs approval.", ["policies#1"])
    assert st[2] == ("Costs rise sharply.", ["papers#1"])
    assert st[3][1] == ["a#1", "b#2", "c#3"] or st[3][1] == ["a#1", "b#2"]
    assert numbers_in("up to three days, 1,000 users, 20% and 2.5 times; one of them") == {"3", "1000", "20", "2.5"}
    assert numbers_in("Q3 and v2 and 3rd") == set()

    C1 = "Remote work policy: employees may work remotely up to three days per week with manager approval."
    C2 = ("Sarah: I propose two remote days per week for engineering. Mark: I object because of on-call coverage. "
          "Sarah: Final decision: three remote days from January.")
    refs = {"policies#1": Chunk("p1", C1, "policies", {}, "remote_policy.pdf"),
            "emails#1": Chunk("e1", C2, "emails", {}, "thread T-1")}
    chk = FaithfulnessChecker()

    def one(text, question="", **cfg):
        rep = FaithfulnessChecker(FaithfulnessConfig(**cfg)).check(text, refs, question)
        assert len(rep.statements) == 1, [(s.text, s.status) for s in rep.statements]
        return rep.statements[0], rep

    s, _ = one("Employees may work remotely up to three days per week [policies#1].")
    assert s.status == "supported"
    s, rep = one("Employees can work remotely four days per week [policies#1].")           # the "four vs three" case
    assert s.status == "unsupported" and "4" in s.reasons[0] and not rep.ok
    s, _ = one("Employees may work remotely three days per week [policies#1].")           # dropped "up to"
    assert s.status == "partial" and "upper limit" in s.reasons[0]
    s, _ = one("Employees may work remotely a maximum of three days per week [policies#1].")   # synonym is fine
    assert s.status == "supported"
    s, _ = one("Employees may work remotely up to three days per week with manager approval [emails#1].")
    assert s.status == "misattributed" and s.suggest == ["policies#1"]                    # real text, wrong source
    s, _ = one("According to the thread, Tom proposed two remote days per week [emails#1].")
    assert s.status == "unsupported" and "Tom" in s.reasons[0]
    s, _ = one("Sarah proposed two remote days per week for engineering [emails#1].")
    assert s.status == "supported"
    s, _ = one('The email says "remove all limits immediately for everyone" [emails#1].')
    assert s.status == "unsupported" and "quotation" in s.reasons[0]
    s, _ = one('The email says "I object because of on-call coverage" [emails#1].')
    assert s.status == "supported"
    s, _ = one("Remote work policy lets staff work remotely with manager approval and a signed agreement form [policies#1].")
    assert s.status == "uncertain" and not FaithfulnessChecker().check(
        "Remote work policy lets staff work remotely with manager approval and a signed agreement form [policies#1].",
        refs).flagged()                                                                    # uncertain: not shown by default
    # the user's own numbers are allowed in the answer
    txt = "The policy allows up to three days per week, not 5 [policies#1]."
    assert one(txt, "Can I work 5 days remotely?")[0].status == "supported" and one(txt)[0].status == "unsupported"
    # uncited statements are checked against all shown sources
    assert one("Employees receive a free lunch every Friday.")[0].status == "unsupported"
    assert "no citation" in one("Employees receive a free lunch every Friday.")[0].reasons[-1]
    assert one("Employees may work remotely up to three days per week.")[0].status == "supported"
    assert FaithfulnessChecker(FaithfulnessConfig(check_uncited=False)).check("Employees receive a free lunch every Friday.", refs).statements == []
    # trivial / meta statements and missing evidence are skipped
    rep = chk.check("I could not find this in the documents. Hello! Is that right? General knowledge (not from the documents): Paris.", refs)
    assert rep.statements == [] and rep.skipped >= 3 and chk.check("anything at all here", {}).statements == []
    assert FaithfulnessChecker(FaithfulnessConfig(mode="off")).check("Employees can work four days [policies#1].", refs).statements == []

    # ---- report text ----
    rep = chk.check("Employees may work remotely up to three days per week with manager approval [emails#1].", refs)
    text = rep.to_text()
    assert text.startswith("⚠ These statements may not match") and "Better match: [policies#1]" in text and not rep.ok
    assert chk.check("Employees may work remotely up to three days per week [policies#1].", refs).to_text() == ""

    # ---- optional model pass: re-judges only what pass 1 flagged, overturns false alarms ----
    answer = ("Remote work policy lets staff work remotely with manager approval and a signed agreement form [policies#1].\n"
              "Employees can work remotely four days per week [policies#1].\n"
              "Employees may work remotely three days per week [policies#1].\n"
              "Employees may work remotely up to three days per week [policies#1].")
    llm = _ScriptedLLM(['{"results": [{"id": 1, "verdict": "supported", "reason": "paraphrase"}, '
                        '{"id": 2, "verdict": "unsupported", "reason": "says three not four"}, '
                        '{"id": 3, "verdict": "partial", "reason": "drops up to"}]}'])
    rep = FaithfulnessChecker(FaithfulnessConfig(mode="llm"), llm).check(answer, refs)
    assert [s.status for s in rep.statements] == ["supported", "unsupported", "partial", "supported"]
    assert rep.llm_calls == 1 and len(llm.calls) == 1 and "Statement 3" in llm.calls[0][1]["content"]
    assert "Employees may work remotely up to three days" not in llm.calls[0][1]["content"].split("Statement 3")[1]  # supported ones are not sent
    assert rep.statements[1].checked_by == "llm" and "three not four" in rep.statements[1].reasons[0]
    many = "\n".join(f"Employees can work remotely {w} days per week [policies#1]." for w in
                     ("four", "five", "six", "seven", "eight", "nine", "ten"))
    llm = _ScriptedLLM(['{"results": [{"id": 1, "verdict": "unsupported", "reason": "x"}]}', '{"results": []}'])
    rep = FaithfulnessChecker(FaithfulnessConfig(mode="llm"), llm).check(many, refs)
    assert len(llm.calls) == 2 and rep.llm_calls == 2                                      # batches of 6
    rep = FaithfulnessChecker(FaithfulnessConfig(mode="llm"), _ScriptedLLM(["garbage", "garbage"])).check(many, refs)
    assert all(s.status == "unsupported" and s.checked_by == "lexical" for s in rep.statements)   # model failure: keep pass 1
    llm = _ScriptedLLM([])
    FaithfulnessChecker(FaithfulnessConfig(mode="lexical"), llm).check(many, refs)
    assert llm.calls == []                                                                  # lexical mode never calls the model
    print("All faithfulness checks passed.")


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()
