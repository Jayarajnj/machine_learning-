# Multi-DB research chat (RAG with session memory)

Conversational RAG over several read-only ChromaDB collections. Python 3.9+. Tested here on 3.12 with **mock models and fake
collections only**: nothing has been run against real ChromaDB data, Gemma 2, the real cross-encoder, or real tokenizers yet.

## Files (in dependency order)
| File | What it does |
|---|---|
| `research_retrieval_core.py` | `Chunk`, metadata-agnostic citation labels (`SourceSpec`), read-only `ChromaRetriever`, `DBRegistry` |
| `research_dedupe.py` | Collapses near-identical chunks within and across DBs, noting where else the text appears |
| `research_pipeline.py` | Per DB: vector + BM25, rank fusion, one batched cross-encoder rerank, shared threshold, top-k, carry-over |
| `research_llm.py` | LLM adapters (Hugging Face / OpenAI / Gemini / any function), JSON helper, standalone-query rewriter |
| `research_budget.py` | Token counters (HF tokenizer, tiktoken, any function) and context-budget helpers |
| `research_router_memory.py` | Router (retrieve / context_only / clarify / chitchat), typed session memory, knowledge state, forget/correct |
| `research_multistep.py` | Planner (a query per DB), evidence judge, bounded second retrieval round |
| `research_context.py` | Shows each hit with its neighbouring chunks or its email thread |
| `research_faith.py` | Checks each answer statement against the chunk it cites (free pass + optional model pass) |
| `research_session.py` | `ResearchSession.ask()`: the full turn loop, prompt building, token budgets, console `chat_loop` |
| `research_eval.py` | Evaluation harness: replays test conversations, reports route/retrieval/citation/memory/cost metrics, sweeps settings |
| `eval_cases_example.json` | Example test conversations (the format to copy) |

Every module has an offline self-test: `python research_session.py` etc. (no models or DBs needed).
Keep all files in one folder. In a notebook, import them, or paste cells in the order above and delete the `from research_...` lines.

## Install (only what you use)
`pip install chromadb sentence-transformers transformers torch` (+ `tiktoken`, `openai`, `google-genai` for those adapters).

## Quick start
```python
from research_retrieval_core import ChromaRetriever, DBRegistry
from research_pipeline import CrossEncoderReranker, RetrievalPipeline
from research_dedupe import DedupeConfig, Deduper
from research_llm import HFChatLLM            # production: GeminiLLM(model=...) / OpenAIChatLLM(model=...)
from research_budget import HFTokenCounter
from research_session import ResearchSession, SessionConfig, chat_loop

reg = DBRegistry()
reg.add(ChromaRetriever.from_path("emails", "/path/to/chroma", "emails_collection",
                                  description="Email conversations and their attachments"))
reg.add(ChromaRetriever.from_path("policies", "/path/to/chroma", "policies_collection",
                                  description="Company policies and procedures"))
for n in reg.names:
    print(reg.get(n).inspect())              # check the metadata fields really exist (has_metadata, fields)

llm = HFChatLLM("google/gemma-2-2b-it")
pipe = RetrievalPipeline(reg, CrossEncoderReranker(device="cuda"),
                         deduper=Deduper(DedupeConfig(db_priority=("policies", "emails"))))
pipe.warm_up()
session = ResearchSession(reg, pipe, llm, config=SessionConfig(
    counter=HFTokenCounter("google/gemma-2-2b-it"), context_window=8192))

r = session.ask("What did the team decide about remote work?")
print(r.display)
session.flush()                              # run the deferred note-keeping AFTER the answer is shown
chat_loop(session, debug=True)               # /state /facts /forget /correct /dbs /debug /reset /quit
```

## What your DBs should store (per chunk, flat values: text, number, true/false)
Chunk id; document name (`source`/`filename`); group (`thread_id` or document id); order (`chunk_index` from 0, and a sortable `date`
for emails); `page`/`section`; `version` where documents have versions; email id/link, sender, subject, `parent_id` for attachments.
Missing metadata never breaks anything: citations then read `chunk <id> (no metadata available)`, and features that need a field
(context expansion, version guard) simply do nothing for that chunk (one log warning per DB).

## First session with real data
1. `inspect()` each DB; write a one-line description for each (the router uses them).
2. Set `db_priority`, the model tokenizer in `SessionConfig(counter=...)`, and custom `SourceSpec` / `ExpansionSpec` only if your field names differ.
3. Write 20-30 test conversations (copy `eval_cases_example.json`), then `python research_eval.py --cases my_cases.json --factory my_module:build_session --out reports/run1`
   (`build_session(**overrides)` returns a NEW `ResearchSession`; wrap the LLM in `CountingLLM` to count calls).
4. Tune with `run_sweep(factory, cases, {"loose": {"min_score": 0.3}, "strict": {"min_score": 0.6}})`; also review the router's mistakes,
   `result.duplicates`, and what the faithfulness check flags.

## Key settings
`SessionConfig`: `context_window`, `counter`, `history_turns`, `defer_bookkeeping` ("lazy" | "thread" | "off"), `faithfulness` ("lexical" | "llm" | "off"),
`allow_context_only`. `PipelineConfig`: `min_score`, `top_k_per_db`, `dedupe`. `MultiStepConfig`: `plan`, `judge`, `max_rounds`. `ExpansionSpec`: `mode`, `window`.

## Not done yet
Embedding-model swap (the DBs must be rebuilt with the new model), calibration of thresholds and router on real questions, clickable email links
(needs the email id/link field), replacing older findings with newer ones, purging history lines when a note is forgotten.
Untested here: the Hugging Face / OpenAI / Gemini adapters, `CrossEncoderReranker`, `TiktokenCounter`, real ChromaDB filters, background-thread mode with a real model.
