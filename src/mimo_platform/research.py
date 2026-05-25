"""Multi-stage research pipeline.

The pipeline runs six stages in order:

1. **plan**      — turn the user question into a list of sub-queries.
2. **search**    — for each sub-query, ask a searcher for candidate documents.
3. **extract**   — pull relevant snippets out of each document.
4. **synthesize**— have the model write a unified answer from the snippets.
5. **cite**      — attach inline citations ``[n]`` to claims using the snippet ids.
6. **report**    — render the final markdown report.

Searchers are pluggable. :class:`OfflineCorpusSearcher` is provided for deterministic
tests — give it a dict ``{doc_id: text}`` and it ranks by simple token overlap so
results are stable across runs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Protocol

from .gateway import GatewayClient


# ------------------------------------------------------------------- data types
@dataclass
class Document:
    """A retrievable document."""

    id: str
    title: str
    text: str
    url: Optional[str] = None


@dataclass
class Snippet:
    """An extracted piece of evidence from a document."""

    doc_id: str
    title: str
    text: str
    url: Optional[str] = None


@dataclass
class ResearchReport:
    """End-to-end output of the pipeline."""

    question: str
    plan: List[str]
    documents: List[Document]
    snippets: List[Snippet]
    synthesis: str
    cited: str
    markdown: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "question": self.question,
                "plan": self.plan,
                "documents": [asdict(d) for d in self.documents],
                "snippets": [asdict(s) for s in self.snippets],
                "synthesis": self.synthesis,
                "cited": self.cited,
                "markdown": self.markdown,
            },
            indent=2,
        )


# --------------------------------------------------------------------- searcher
class Searcher(Protocol):
    """Anything that can return documents for a query."""

    def search(self, query: str, k: int = 5) -> List[Document]:  # pragma: no cover
        ...


class OfflineCorpusSearcher:
    """Deterministic searcher over an in-memory corpus.

    Ranks by token-overlap (a tiny BM25-like score) so the same query always
    returns the same documents in the same order. Useful in unit tests.
    """

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

    def __init__(self, corpus: Dict[str, str] | List[Document]) -> None:
        if isinstance(corpus, dict):
            self.docs: List[Document] = [
                Document(id=doc_id, title=doc_id, text=text)
                for doc_id, text in corpus.items()
            ]
        else:
            self.docs = list(corpus)

    @classmethod
    def _tokens(cls, text: str) -> List[str]:
        return [t.lower() for t in cls._TOKEN_RE.findall(text)]

    def search(self, query: str, k: int = 5) -> List[Document]:
        q_tokens = set(self._tokens(query))
        scored: List[tuple[float, Document]] = []
        for doc in self.docs:
            d_tokens = self._tokens(doc.text + " " + doc.title)
            if not d_tokens:
                continue
            overlap = sum(1 for t in d_tokens if t in q_tokens)
            score = overlap / (len(d_tokens) ** 0.5)
            if score > 0:
                scored.append((score, doc))
        # deterministic tie-break by id
        scored.sort(key=lambda x: (-x[0], x[1].id))
        return [d for _, d in scored[:k]]


# ----------------------------------------------------------------------- stages
PLAN_SYSTEM = (
    "You are a research planner. Given a user question, list 3-5 short, "
    "specific sub-queries that would together cover the topic. Output one per line, "
    "no numbering, no extra prose."
)

SYNTH_SYSTEM = (
    "You are a careful research analyst. Using ONLY the provided snippets, "
    "write a concise, well-structured answer to the user's question. Do not invent facts. "
    "Refer to evidence by its bracketed id like [1], [2]. Keep it under ~400 words."
)


def stage_plan(
    gateway: GatewayClient, combo: str, question: str
) -> List[str]:
    """Stage 1: produce a list of sub-queries for ``question``."""
    reply = gateway.chat(
        combo,
        question,
        messages=[
            {"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": question},
        ],
    )
    queries = [
        line.strip(" -*\t").rstrip(".")
        for line in reply.splitlines()
        if line.strip()
    ]
    # fall back to the original question if the planner returned nothing useful
    return queries or [question]


def stage_search(
    searcher: Searcher, plan: List[str], k_per_query: int = 3
) -> List[Document]:
    """Stage 2: gather documents for each sub-query, de-duplicated by id."""
    seen: Dict[str, Document] = {}
    for q in plan:
        for doc in searcher.search(q, k=k_per_query):
            seen.setdefault(doc.id, doc)
    return list(seen.values())


def stage_extract(
    documents: List[Document], question: str, max_snippets: int = 8
) -> List[Snippet]:
    """Stage 3: pull the most relevant sentence(s) from each document.

    A lightweight, deterministic extractor: split into sentences, score each by
    query-token overlap, keep the best one per document.
    """
    q_tokens = set(OfflineCorpusSearcher._tokens(question))
    snippets: List[tuple[float, Snippet]] = []
    sent_re = re.compile(r"(?<=[\.\!\?])\s+")
    for doc in documents:
        best: Optional[tuple[float, str]] = None
        for sentence in sent_re.split(doc.text.strip()):
            if not sentence.strip():
                continue
            s_tokens = OfflineCorpusSearcher._tokens(sentence)
            if not s_tokens:
                continue
            overlap = sum(1 for t in s_tokens if t in q_tokens)
            score = overlap / (len(s_tokens) ** 0.5)
            if best is None or score > best[0]:
                best = (score, sentence.strip())
        if best and best[0] > 0:
            snippets.append(
                (best[0], Snippet(doc_id=doc.id, title=doc.title, text=best[1], url=doc.url))
            )
    snippets.sort(key=lambda x: (-x[0], x[1].doc_id))
    return [s for _, s in snippets[:max_snippets]]


def _format_snippets(snippets: List[Snippet]) -> str:
    return "\n".join(
        f"[{i}] ({s.doc_id} — {s.title}) {s.text}"
        for i, s in enumerate(snippets, 1)
    )


def stage_synthesize(
    gateway: GatewayClient,
    combo: str,
    question: str,
    snippets: List[Snippet],
) -> str:
    """Stage 4: ask the model to write a synthesized answer from the snippets."""
    if not snippets:
        return "_No evidence was retrieved for this question._"
    user = (
        f"Question: {question}\n\n"
        f"Evidence snippets:\n{_format_snippets(snippets)}\n\n"
        "Write the answer now."
    )
    return gateway.chat(
        combo,
        user,
        messages=[
            {"role": "system", "content": SYNTH_SYSTEM},
            {"role": "user", "content": user},
        ],
    )


_CITATION_RE = re.compile(r"\[(\d+)\]")


def stage_cite(synthesis: str, snippets: List[Snippet]) -> str:
    """Stage 5: rewrite ``[n]`` citations as ``[n](doc_id)`` markdown links.

    Citations referring to indices outside the snippet list are dropped so we
    never emit broken references.
    """

    def repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= len(snippets):
            s = snippets[idx - 1]
            target = s.url or f"#ref-{s.doc_id}"
            return f"[{idx}]({target})"
        return ""

    return _CITATION_RE.sub(repl, synthesis)


def stage_report(
    question: str,
    plan: List[str],
    snippets: List[Snippet],
    cited: str,
) -> str:
    """Stage 6: assemble the final markdown report."""
    lines = [f"# Research report: {question}", "", "## Plan", ""]
    for q in plan:
        lines.append(f"- {q}")
    lines += ["", "## Answer", "", cited, "", "## References", ""]
    for i, s in enumerate(snippets, 1):
        url = f" — {s.url}" if s.url else ""
        lines.append(f"{i}. <a id='ref-{s.doc_id}'></a>**{s.title}** ({s.doc_id}){url}")
        lines.append(f"   > {s.text}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- driver
def run_research(
    gateway: GatewayClient,
    combo: str,
    question: str,
    searcher: Searcher,
    *,
    k_per_query: int = 3,
    max_snippets: int = 8,
) -> ResearchReport:
    """Run the full 6-stage pipeline and return a :class:`ResearchReport`."""
    plan = stage_plan(gateway, combo, question)
    documents = stage_search(searcher, plan, k_per_query=k_per_query)
    snippets = stage_extract(documents, question, max_snippets=max_snippets)
    synthesis = stage_synthesize(gateway, combo, question, snippets)
    cited = stage_cite(synthesis, snippets)
    markdown = stage_report(question, plan, snippets, cited)
    return ResearchReport(
        question=question,
        plan=plan,
        documents=documents,
        snippets=snippets,
        synthesis=synthesis,
        cited=cited,
        markdown=markdown,
    )


def write_report(report: ResearchReport, output: Path | str) -> Path:
    """Write ``report.markdown`` to ``output`` and return the resolved path."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.markdown, encoding="utf-8")
    return out
