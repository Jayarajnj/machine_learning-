# %% [markdown]
# # Multi-DB research chat: LLM adapter + query rewriter (step 3)
# One tiny interface, `llm.generate(messages) -> str`, so the dev model (Gemma 2) and the
# production model (Gemini / OpenAI flagship) are swapped by changing one line.
# Everything downstream (rewriter, router, memory extractor, answerer) talks only to this.

# %%
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

log = logging.getLogger("research_llm")

# A message is {"role": "system" | "user" | "assistant", "content": str}


class LLM(Protocol):
    def generate(self, messages: list, max_tokens: int = 512, temperature: float = 0.0) -> str: ...


# %% [markdown]
# ## Cell 1: message preparation + adapters
# Gemma 2's chat template has NO system role and requires strictly alternating
# user/assistant turns. `prepare_messages` fixes both, so callers never have to care.

# %%
def prepare_messages(messages: list, supports_system: bool = True) -> list:
    """Optionally fold system text into the first user message, and merge consecutive
    same-role messages (needed by templates that demand alternation)."""
    msgs = [dict(m) for m in messages]
    if not supports_system:
        sys_parts = [m["content"] for m in msgs if m["role"] == "system"]
        msgs = [m for m in msgs if m["role"] != "system"]
        if sys_parts:
            prefix = "\n\n".join(sys_parts)
            if msgs and msgs[0]["role"] == "user":
                msgs[0]["content"] = prefix + "\n\n" + msgs[0]["content"]
            else:
                msgs.insert(0, {"role": "user", "content": prefix})
    merged: list = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(m)
    return merged


class CallableLLM:
    """Wrap any function fn(messages, max_tokens, temperature) -> str (handy for tests/custom backends)."""
    def __init__(self, fn: Callable[[list, int, float], str]):
        self.fn = fn

    def generate(self, messages, max_tokens=512, temperature=0.0) -> str:
        return self.fn(messages, max_tokens, temperature)


class HFChatLLM:
    """Local Hugging Face chat model (dev: Gemma 2 it). Loaded lazily on first call.
    T4 note: no native bfloat16. If output is garbled/NaN with fp16, try float32 (small models)
    or 4-bit quantisation via `model_kwargs`."""
    def __init__(self, model_id: str = "google/gemma-2-2b-it", supports_system: bool = False,
                 torch_dtype: Any = "auto", device_map: str = "auto", **model_kwargs):
        self.model_id, self.supports_system = model_id, supports_system
        self.torch_dtype, self.device_map, self.model_kwargs = torch_dtype, device_map, model_kwargs
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=self.torch_dtype, device_map=self.device_map, **self.model_kwargs)
        return self._tok, self._model

    def generate(self, messages, max_tokens=512, temperature=0.0) -> str:
        tok, model = self._load()
        msgs = prepare_messages(messages, supports_system=self.supports_system)
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen_kwargs = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        out = model.generate(**inputs, **gen_kwargs)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OpenAIChatLLM:
    """OpenAI (or any OpenAI-compatible server via base_url, e.g. vLLM/Ollama serving Gemma).
    UNTESTED here: verify parameter names against the current SDK docs for your model.
    Some reasoning models reject `temperature`; set send_temperature=False for those."""
    def __init__(self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 send_temperature: bool = True, **extra):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model, self.send_temperature, self.extra = model, send_temperature, extra

    def generate(self, messages, max_tokens=512, temperature=0.0) -> str:
        kwargs = dict(model=self.model, messages=prepare_messages(messages),
                      max_completion_tokens=max_tokens, **self.extra)
        if self.send_temperature:
            kwargs["temperature"] = temperature
        r = self.client.chat.completions.create(**kwargs)
        return r.choices[0].message.content or ""


class GeminiLLM:
    """Google Gemini via the `google-genai` SDK. UNTESTED here: verify against current docs."""
    def __init__(self, model: str, api_key: Optional[str] = None):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, messages, max_tokens=512, temperature=0.0) -> str:
        from google.genai import types
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
        contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                  parts=[types.Part(text=m["content"])])
                    for m in prepare_messages(messages) if m["role"] != "system"]
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                          max_output_tokens=max_tokens)
        r = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
        return r.text or ""


# %% [markdown]
# ## Cell 2: robust JSON output
# Small local models often wrap JSON in prose or code fences, or break it. The router and
# the memory extractor both need structured output, so this lives in one place:
# tolerant extraction + automatic retry with a correction message.

# %%
class LLMJSONError(ValueError):
    pass


def extract_json(text: str) -> Optional[Any]:
    """Pull the first valid JSON object/array out of an LLM reply (fences/prose tolerated)."""
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for start, ch in enumerate(t):
        if ch not in "{[":
            continue
        depth, in_str, esc = 0, False, False
        for end in range(start, len(t)):
            c = t[end]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:end + 1])
                    except Exception:
                        break          # this candidate was invalid; try the next opening bracket
    return None


def generate_json(llm: LLM, messages: list, required_keys: tuple = (), retries: int = 2,
                  max_tokens: int = 400) -> dict:
    """Ask for a JSON object; on failure show the model its bad reply and ask again."""
    msgs = list(messages)
    last = ""
    for _ in range(retries + 1):
        last = llm.generate(msgs, max_tokens=max_tokens, temperature=0.0)
        obj = extract_json(last)
        if isinstance(obj, dict) and all(k in obj for k in required_keys):
            return obj
        msgs = list(messages) + [
            {"role": "assistant", "content": last},
            {"role": "user", "content": "That was not valid JSON"
             + (f" with the keys {list(required_keys)}" if required_keys else "")
             + ". Reply again with ONLY the JSON object, nothing else."}]
    raise LLMJSONError(f"No valid JSON after {retries + 1} attempts. Last reply: {last[:200]!r}")


# %% [markdown]
# ## Cell 3: standalone query rewriter
# Used ONLY for retrieval (generation still sees the real history and the user's original
# wording). Built for small models: few-shot examples, temperature 0, strict output
# cleaning, and a safe fallback to the original message whenever anything looks wrong.

# %%
REWRITE_SYSTEM = """You rewrite the user's latest message into a standalone search query for a document database.
Rules:
- Resolve pronouns and references ("it", "that", "the second paper", "its limitations") using the conversation.
- Keep names, numbers, acronyms and technical terms exactly as written.
- Do NOT answer the question. Do NOT add facts that are not in the conversation.
- If the message is already self-contained, return it unchanged.
- Output ONLY the query on a single line. No quotes, no explanation.

Examples
Conversation:
User: What are the main findings of the 2023 climate adaptation report?
Assistant: It finds that adaptation costs rise sharply under high emissions...
Latest user message: What about its limitations?
Standalone query: What are the limitations of the 2023 climate adaptation report?

Conversation:
User: Tell me about the BERT paper.
Assistant: BERT is a bidirectional transformer pre-trained with masked language modelling...
Latest user message: And how does that compare to GPT-2?
Standalone query: How does BERT compare to GPT-2?

Conversation:
User: Summarise the Q3 budget review.
Assistant: Spending exceeded plan in two departments...
Latest user message: What is the capital of France?
Standalone query: What is the capital of France?"""

_REFUSALS = ("i cannot", "i can't", "i'm sorry", "sorry", "as an ai", "i am unable")


def format_history(history: list, max_msgs: int = 6, max_user_chars: int = 500,
                   max_assistant_chars: int = 400) -> str:
    """Compact transcript of the most recent messages (long answers are cut: they are only
    needed to resolve what 'it'/'that' refers to)."""
    lines = []
    for m in history[-max_msgs:]:
        who = "User" if m["role"] == "user" else "Assistant"
        limit = max_user_chars if m["role"] == "user" else max_assistant_chars
        txt = " ".join(str(m["content"]).split())
        lines.append(f"{who}: {txt if len(txt) <= limit else txt[:limit] + '...'}")
    return "\n".join(lines)


def clean_query(raw: str) -> str:
    lines = [l.strip() for l in (raw or "").strip().splitlines() if l.strip()]
    if not lines:
        return ""
    q = re.sub(r"^(standalone\s+query|rewritten(\s+query)?|query)\s*[:\-]\s*", "", lines[0], flags=re.I)
    return q.strip().strip("\"'`“”‘’").strip()


@dataclass
class RewriteResult:
    query: str                 # what to send to retrieval
    rewritten: bool            # True if it differs from the user's message
    used_fallback: bool        # True if the LLM output was rejected / failed
    reason: str
    raw_output: str = ""


class QueryRewriter:
    def __init__(self, llm: LLM, max_history_msgs: int = 10, max_query_chars: int = 300,
                 max_tokens: int = 80):
        self.llm, self.max_history_msgs = llm, max_history_msgs
        self.max_query_chars, self.max_tokens = max_query_chars, max_tokens

    def rewrite(self, user_message: str, history: list) -> RewriteResult:
        """history = earlier messages only (NOT including `user_message`)."""
        if not history:
            return RewriteResult(user_message, False, False, "no history: nothing to resolve")

        convo = format_history(history, max_msgs=self.max_history_msgs)
        prompt = (f"Conversation:\n{convo}\nLatest user message: {user_message}\nStandalone query:")
        try:
            raw = self.llm.generate(
                [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": prompt}],
                max_tokens=self.max_tokens, temperature=0.0)
        except Exception as e:                                   # noqa: BLE001
            log.warning("Rewrite LLM call failed: %s", e)
            return RewriteResult(user_message, False, True, f"llm error: {e}")

        q = clean_query(raw)
        if not q:
            return RewriteResult(user_message, False, True, "empty output", raw)
        if len(q) > self.max_query_chars:
            return RewriteResult(user_message, False, True, "output too long (likely an answer)", raw)
        if q.lower().startswith(_REFUSALS):
            return RewriteResult(user_message, False, True, "refusal-like output", raw)
        changed = q.lower() != user_message.strip().lower()
        return RewriteResult(q, changed, False, "ok", raw)


# %% [markdown]
# ## Cell 4: offline smoke test (scripted fake LLM, no model needed)

# %%
class _ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, messages, max_tokens=512, temperature=0.0):
        self.calls.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _smoke_test():
    # 1. message preparation (Gemma-style: no system role, alternating turns)
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "a"},
            {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]
    p = prepare_messages(msgs, supports_system=False)
    assert [m["role"] for m in p] == ["user", "assistant"] and p[0]["content"].startswith("SYS\n\na")
    assert prepare_messages(msgs)[0]["role"] == "system"

    # 2. tolerant JSON extraction
    assert extract_json('Sure!\n```json\n{"a": 1, "b": "x}y"}\n```\nDone') == {"a": 1, "b": "x}y"}
    assert extract_json('noise {bad json} then {"ok": true}') == {"ok": True}
    assert extract_json("no json here") is None

    # 3. generate_json retries with a correction message
    llm = _ScriptedLLM(["I think it is retrieval", '{"route": "retrieve"}'])
    out = generate_json(llm, [{"role": "user", "content": "route?"}], required_keys=("route",))
    assert out == {"route": "retrieve"} and len(llm.calls) == 2
    assert llm.calls[1][-1]["content"].startswith("That was not valid JSON")
    try:
        generate_json(_ScriptedLLM(["x", "y", "z"]), [{"role": "user", "content": "q"}], ("k",))
        raise AssertionError("should have raised")
    except LLMJSONError:
        pass

    # 4. rewriter
    hist = [{"role": "user", "content": "What are the main findings of the 2023 climate adaptation report?"},
            {"role": "assistant", "content": "It finds adaptation costs rise sharply under high emissions."}]
    msg = "What about its limitations?"

    r = QueryRewriter(_ScriptedLLM([])).rewrite(msg, [])           # no history -> no LLM call
    assert r.query == msg and not r.rewritten

    llm = _ScriptedLLM(['Standalone query: "What are the limitations of the 2023 climate adaptation report?"\nextra'])
    r = QueryRewriter(llm).rewrite(msg, hist)
    assert r.rewritten and not r.used_fallback
    assert r.query == "What are the limitations of the 2023 climate adaptation report?"
    assert "Latest user message: What about its limitations?" in llm.calls[0][1]["content"]

    for bad, why in [("", "empty"), ("x" * 400, "too long"), ("I'm sorry, I can't help", "refusal")]:
        r = QueryRewriter(_ScriptedLLM([bad])).rewrite(msg, hist)
        assert r.query == msg and r.used_fallback, why
    r = QueryRewriter(_ScriptedLLM([RuntimeError("boom")])).rewrite(msg, hist)
    assert r.query == msg and r.used_fallback

    unchanged = QueryRewriter(_ScriptedLLM(["What is the capital of France?"])).rewrite(
        "What is the capital of France?", hist)
    assert not unchanged.rewritten and not unchanged.used_fallback
    print("All LLM-layer checks passed.")


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()


# %% [markdown]
# ## Real usage
# ```python
# llm = HFChatLLM("google/gemma-2-2b-it")                  # dev (local)
# # llm = GeminiLLM(model="<model name>", api_key="...")   # production
# # llm = OpenAIChatLLM(model="<model name>", api_key="...")
# rewriter = QueryRewriter(llm)
# rw = rewriter.rewrite(user_message, history)   # history = earlier turns only
# print(rw.query, rw.used_fallback, rw.reason)
# res = pipe.retrieve(rw.query, carry_over=working_set)
# ```
