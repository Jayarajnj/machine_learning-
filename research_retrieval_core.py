# %% [markdown]
# # Multi-DB research chat: retrieval core (step 1)
# Metadata-agnostic: works with ANY metadata fields. Read-only: never writes to a DB.
# `# %%` markers make each block a notebook cell (Jupyter / Colab / VS Code).

# %%
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

log = logging.getLogger("research_core")


# %% [markdown]
# ## Cell 1: how a chunk's source is described
# Nothing is hard-coded to a schema. A `SourceSpec` lists *candidate* metadata keys
# (first match wins) for the document name and location. All other metadata is still
# carried on the chunk and shown generically as `key=value`.

# %%
DEFAULT_DOC_KEYS = ("source", "filename", "file_name", "file", "document",
                    "doc_name", "doc", "title", "path", "url")
DEFAULT_LOC_KEYS = ("page", "page_number", "page_no", "section", "heading",
                    "chapter", "chunk_index", "chunk")


def _blank(v: Any) -> bool:
    return v is None or v == ""


def _fmt(v: Any, n: int) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 1] + "…"


@dataclass
class SourceSpec:
    """Per-DB rules for turning raw metadata into a citation label."""
    doc_keys: tuple = DEFAULT_DOC_KEYS
    loc_keys: tuple = DEFAULT_LOC_KEYS
    hide_keys: tuple = ()          # metadata keys never shown in the label
    show_extra: bool = True        # show remaining metadata as key=value
    max_extra: int = 6             # cap on how many extra fields appear in the label
    max_value_len: int = 80
    custom: Optional[Callable[[str, str, dict], str]] = None  # full override: (db, chunk_id, metadata) -> label
    missing_label: str = "no metadata available"   # shown when a chunk has no usable metadata at all
    no_name_label: str = "no document name"        # shown when it has metadata but none that names the document

    def label(self, db: str, chunk_id: str, metadata: Optional[dict]) -> str:
        md = metadata or {}
        if self.custom:
            return self.custom(db, chunk_id, md)
        md = {k: v for k, v in md.items() if not _blank(v)}      # blank values count as missing
        if not md:
            return f"chunk {chunk_id} ({self.missing_label})"

        used: set = set()

        doc = None
        for k in self.doc_keys:
            if k in md and not _blank(md[k]):
                doc, used = md[k], used | {k}
                break
        if isinstance(doc, str) and "://" not in doc:      # file path -> file name
            doc = os.path.basename(doc.replace("\\", "/")) or doc

        loc = []
        for k in self.loc_keys:
            if k in md and not _blank(md[k]):
                loc.append(f"{k}={_fmt(md[k], self.max_value_len)}")
                used.add(k)

        extra = []
        if self.show_extra:
            for k, v in md.items():
                if k in used or k in self.hide_keys or _blank(v):
                    continue
                extra.append(f"{k}={_fmt(v, self.max_value_len)}")
                if len(extra) >= self.max_extra:
                    break

        parts = [_fmt(doc, self.max_value_len) if doc is not None else f"chunk {chunk_id} ({self.no_name_label})"]
        if loc:
            parts.append(", ".join(loc))
        if extra:
            parts.append("; ".join(extra))
        return " | ".join(parts)


# %%
@dataclass
class Chunk:
    id: str
    text: str
    db: str                                   # which vector DB it came from (strictly tracked)
    metadata: dict = field(default_factory=dict)   # raw metadata, untouched, any fields
    source: str = ""                          # precomputed citation label
    scores: dict = field(default_factory=dict)     # e.g. {"vector": .., "bm25": .., "rerank": ..}
    context: str = ""                         # hit + neighbouring chunks in order (set by context expansion)
    context_ids: list = field(default_factory=list)   # ids of the chunks inside `context`
    also_in: list = field(default_factory=list)       # other places the same text appears ("db: source"), set by dedupe

    @property
    def uid(self) -> str:
        """Globally unique id (ids may repeat across DBs)."""
        return f"{self.db}::{self.id}"

    @property
    def full_text(self) -> str:
        """What the answering model should read: the expanded passage if there is one."""
        return self.context or self.text


# %% [markdown]
# ## Cell 2: read-only Chroma retriever
# * Never creates or modifies anything (`get_collection`, never `get_or_create`).
# * Owns its own embedding function, so DBs built with different models can coexist.
# * `where` passes straight through to Chroma, so any metadata field can be filtered on.
# * `inspect()` discovers the metadata fields of a DB once it exists.

# %%
class ChromaRetriever:
    def __init__(self, name: str, collection, description: str = "",
                 embedding_fn: Optional[Callable[[list], list]] = None,
                 source_spec: Optional[SourceSpec] = None):
        """
        name:          label used everywhere (prompt, citations, memory)
        collection:    an existing chromadb Collection
        embedding_fn:  texts -> vectors; must match the model the DB was built with.
                       None = let the collection use its own embedding function.
        """
        self.name = name
        self.collection = collection
        self.description = description
        self.embedding_fn = embedding_fn
        self.source_spec = source_spec or SourceSpec()
        self.space = self._detect_space()

    @classmethod
    def from_path(cls, name: str, path: str, collection_name: str, **kwargs) -> "ChromaRetriever":
        import chromadb
        if not os.path.isdir(path):      # PersistentClient would silently create it
            raise FileNotFoundError(f"Chroma path not found (read-only mode): {path}")
        client = chromadb.PersistentClient(path=path)
        return cls(name, client.get_collection(collection_name), **kwargs)

    # -- helpers ------------------------------------------------------------
    def _detect_space(self) -> str:
        meta = getattr(self.collection, "metadata", None) or {}
        space = meta.get("hnsw:space")
        if not space:
            try:
                space = (getattr(self.collection, "configuration", None) or {}).get("hnsw", {}).get("space")
            except Exception:
                space = None
        return space or "l2"             # Chroma's default

    def _to_similarity(self, dist: float) -> float:
        """Higher = more similar. Only meaningful for ordering within one DB."""
        if self.space in ("cosine", "ip"):
            return 1.0 - dist
        return 1.0 / (1.0 + dist)        # squared-L2

    def count(self) -> int:
        return self.collection.count()

    def get_by_ids(self, ids: list) -> list:
        """Fetch specific chunks by id (used for keyword hits the vector search missed)."""
        if not ids:
            return []
        res = self.collection.get(ids=list(ids), include=["documents", "metadatas"])
        return self._rows_to_chunks(res)

    def get_where(self, where: dict, limit: Optional[int] = None) -> list:
        """Fetch chunks by a Chroma metadata filter, no query needed (used for neighbour/thread expansion)."""
        res = self.collection.get(where=where, limit=limit, include=["documents", "metadatas"])
        return self._rows_to_chunks(res)

    def _rows_to_chunks(self, res: dict) -> list:
        out = []
        for cid, text, md in zip(res["ids"], res["documents"], res["metadatas"]):
            md = dict(md or {})
            out.append(Chunk(id=str(cid), text=text or "", db=self.name, metadata=md,
                             source=self.source_spec.label(self.name, str(cid), md)))
        return out

    def iter_documents(self, batch: int = 1000):
        """Yield (ids, texts) batches over the whole collection (read-only)."""
        offset = 0
        while True:
            res = self.collection.get(limit=batch, offset=offset, include=["documents"])
            ids = res["ids"]
            if not ids:
                break
            yield ids, [d or "" for d in res["documents"]]
            offset += len(ids)

    # -- main API -----------------------------------------------------------
    def search(self, query: str, k: int = 20, where: Optional[dict] = None,
               where_document: Optional[dict] = None) -> list:
        n = self.count()
        if n == 0:
            return []
        kwargs: dict = dict(n_results=min(k, n),
                            include=["documents", "metadatas", "distances"])
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document
        if self.embedding_fn is not None:
            kwargs["query_embeddings"] = self.embedding_fn([query])
        else:
            kwargs["query_texts"] = [query]

        res = self.collection.query(**kwargs)
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        chunks = []
        for cid, text, md, d in zip(ids, docs, metas, dists):
            md = dict(md or {})
            chunks.append(Chunk(
                id=str(cid),
                text=text or "",
                db=self.name,
                metadata=md,
                source=self.source_spec.label(self.name, str(cid), md),
                scores={"vector": self._to_similarity(d), "distance": d},
            ))
        return chunks

    def inspect(self, sample: int = 200) -> dict:
        """Discover which metadata fields exist, their types and example values."""
        res = self.collection.get(limit=sample, include=["metadatas"])
        fields: dict = {}
        metas = res.get("metadatas") or []
        for md in metas:
            for k, v in (md or {}).items():
                f = fields.setdefault(k, {"present_in": 0, "types": set(), "examples": []})
                f["present_in"] += 1
                f["types"].add(type(v).__name__)
                if len(f["examples"]) < 3 and v not in f["examples"]:
                    f["examples"].append(v)
        return {"db": self.name, "space": self.space, "total_chunks": self.count(),
                "sampled": len(metas), "has_metadata": bool(fields),
                "fields": {k: {**v, "types": sorted(v["types"])} for k, v in fields.items()}}


# %% [markdown]
# ## Cell 3: registry for any number of DBs, plus prompt rendering
# Results stay grouped per DB so the LLM always knows which chunk came from which DB.

# %%
class DBRegistry:
    def __init__(self):
        self._retrievers: dict = {}

    def add(self, retriever: ChromaRetriever) -> "DBRegistry":
        if retriever.name in self._retrievers:
            raise ValueError(f"DB name already registered: {retriever.name}")
        self._retrievers[retriever.name] = retriever
        return self

    def get(self, name: str) -> ChromaRetriever:
        return self._retrievers[name]

    @property
    def names(self) -> list:
        return list(self._retrievers)

    def descriptions(self) -> dict:
        """{db_name: description} (empty string when none was given)."""
        return {n: (r.description or "") for n, r in self._retrievers.items()}

    def __len__(self) -> int:
        return len(self._retrievers)

    def search_all(self, query: str, k: int = 20, names: Optional[list] = None,
                   where: Optional[dict] = None) -> dict:
        """Search every DB (or only `names`). Returns {db_name: [Chunk, ...]}.
        A failing DB is logged and returns [] so one bad DB doesn't break the turn."""
        out: dict = {}
        for name in (names or self.names):
            try:
                out[name] = self._retrievers[name].search(query, k=k, where=where)
            except Exception as e:                      # noqa: BLE001
                log.warning("Search failed for DB %r: %s", name, e)
                out[name] = []
        return out


def render_context(grouped: dict) -> str:
    """Per-DB labelled context block for the generation prompt."""
    lines = []
    for db, chunks in grouped.items():
        lines.append(f"[DB: {db}]")
        if not chunks:
            lines.append("  (no relevant results)")
            continue
        for i, c in enumerate(chunks, 1):
            lines.append(f"  <{db}#{i}> source: {c.source}")
            lines.append("  " + c.text.strip().replace("\n", "\n  "))
        lines.append("")
    return "\n".join(lines).strip()


# %% [markdown]
# ## Cell 4: offline smoke test (no real DB needed)
# A tiny fake collection mimics Chroma's API with deliberately different metadata
# schemas per DB, to prove nothing is tied to specific fields.

# %%
def _fake_match(md, where) -> bool:
    """Tiny subset of Chroma's `where` language: equality, $eq, $gte, $lte, $and."""
    md = md or {}
    if "$and" in where:
        return all(_fake_match(md, w) for w in where["$and"])
    for k, cond in where.items():
        v = md.get(k)
        if isinstance(cond, dict):
            for op, x in cond.items():
                if v is None or (op == "$gte" and not v >= x) or (op == "$lte" and not v <= x) or (op == "$eq" and v != x):
                    return False
        elif v != cond:
            return False
    return True


class _FakeCollection:
    def __init__(self, rows, metadata=None):
        self.rows, self.metadata = rows, metadata or {}

    def count(self):
        return len(self.rows)

    def get(self, ids=None, limit=None, offset=0, include=None, where=None):
        rows = [r for r in self.rows if (ids is None or r[0] in ids) and (not where or _fake_match(r[2], where))]
        rows = rows[offset: (offset + limit) if limit is not None else None]
        return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows],
                "metadatas": [r[2] for r in rows]}

    def query(self, n_results, include, query_texts=None, query_embeddings=None, where=None, **_):
        rows = self.rows
        if where:
            rows = [r for r in rows if _fake_match(r[2], where)]
        rows = rows[:n_results]
        return {"ids": [[r[0] for r in rows]], "documents": [[r[1] for r in rows]],
                "metadatas": [[r[2] for r in rows]],
                "distances": [[0.1 * (i + 1) for i in range(len(rows))]]}


def _smoke_test():
    papers = _FakeCollection(
        [("p1", "Adaptation costs rise sharply under high emissions.",
          {"source": "/data/climate_2023.pdf", "page": 14, "author": "Lee", "year": 2023}),
         ("p2", "Limitations: sparse data for small island states.",
          {"source": "/data/climate_2023.pdf", "page": 31, "year": 2023})],
        metadata={"hnsw:space": "cosine"})
    reports = _FakeCollection(                      # totally different schema, one row with None metadata
        [("r1", "Budget overruns were reported in Q3.", {"report_title": "Q3 Review", "dept": "Ops", "rev": 2}),
         ("r2", "Text with no metadata at all.", None)])
    empty = _FakeCollection([])

    reg = (DBRegistry()
           .add(ChromaRetriever("papers", papers))
           .add(ChromaRetriever("reports", reports,
                                source_spec=SourceSpec(doc_keys=("report_title",), hide_keys=("rev",))))
           .add(ChromaRetriever("empty_db", empty)))

    grouped = reg.search_all("limitations of the report", k=5)
    print(render_context(grouped))
    print("\n-- filtered by arbitrary metadata (where={'page': 31}) --")
    print(render_context(reg.search_all("limitations", k=5, names=["papers"], where={"page": 31})))
    # missing metadata never breaks anything; it is shown explicitly instead
    spec = SourceSpec()
    assert spec.label("d", "c1", None) == "chunk c1 (no metadata available)"
    assert spec.label("d", "c1", {}) == "chunk c1 (no metadata available)"
    assert spec.label("d", "c1", {"source": "", "page": None}) == "chunk c1 (no metadata available)"
    assert spec.label("d", "c1", {"thread_id": "T-1"}) == "chunk c1 (no document name) | thread_id=T-1"
    assert spec.label("d", "c1", {"source": "a.pdf", "page": ""}) == "a.pdf"
    assert SourceSpec(missing_label="n/a").label("d", "c1", {}) == "chunk c1 (n/a)"
    assert ChromaRetriever("empty", _FakeCollection([("x", "t", None)])).inspect()["has_metadata"] is False
    print("\n-- inspect() --")
    print(reg.get("papers").inspect())


if __name__ == "__main__" or "get_ipython" in globals():
    _smoke_test()


# %% [markdown]
# ## When you have a real DB
# ```python
# reg = DBRegistry()
# reg.add(ChromaRetriever.from_path("papers", "/path/to/chroma", "papers_collection"))
# print(reg.get("papers").inspect())      # see the real metadata fields, then tune SourceSpec if needed
# ```
