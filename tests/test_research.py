"""Tests for the research pipeline — fully offline (no real LLM calls)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from mimo_platform.research import (
    Document,
    OfflineCorpusSearcher,
    ResearchReport,
    Snippet,
    run_research,
    stage_cite,
    stage_extract,
    stage_plan,
    stage_report,
    stage_search,
    stage_synthesize,
    write_report,
)


CORPUS = {
    "doc1": "Python is a high-level programming language. It is widely used.",
    "doc2": "Rust is a systems programming language with memory safety guarantees.",
    "doc3": "The quick brown fox jumps over the lazy dog. Pangrams contain every letter.",
    "doc4": "Machine learning models require large datasets for training. Python is popular for ML.",
    "doc5": "Python concurrency uses asyncio for asynchronous programming patterns.",
}


# ── OfflineCorpusSearcher ────────────────────────────────────────────────────


class TestOfflineCorpusSearcher:
    def test_search_returns_documents(self):
        s = OfflineCorpusSearcher(CORPUS)
        hits = s.search("python programming", k=3)
        assert len(hits) > 0
        assert len(hits) <= 3
        assert all(isinstance(h, Document) for h in hits)

    def test_python_matches_relevant(self):
        s = OfflineCorpusSearcher(CORPUS)
        hits = s.search("python", k=5)
        ids = {h.id for h in hits}
        # Python-related docs should appear
        assert "doc1" in ids or "doc5" in ids or "doc4" in ids

    def test_no_match(self):
        s = OfflineCorpusSearcher({"doc1": "alpha beta gamma"})
        hits = s.search("zeta omicron", k=5)
        assert hits == []

    def test_deterministic(self):
        s = OfflineCorpusSearcher(CORPUS)
        a = s.search("python", k=5)
        b = s.search("python", k=5)
        assert [d.id for d in a] == [d.id for d in b]

    def test_with_document_list(self):
        docs = [Document(id="a", title="A", text="hello world")]
        s = OfflineCorpusSearcher(docs)
        hits = s.search("hello", k=1)
        assert len(hits) == 1
        assert hits[0].id == "a"


# ── stage_plan ───────────────────────────────────────────────────────────────


class TestStagePlan:
    def test_basic_plan(self):
        mock_gw = MagicMock()
        mock_gw.chat.return_value = "- What is Python?\n- Who created Python?\n- When was it released?"
        queries = stage_plan(mock_gw, "combo", "Tell me about Python")
        assert len(queries) == 3
        assert all(q for q in queries)

    def test_fallback_when_empty(self):
        mock_gw = MagicMock()
        mock_gw.chat.return_value = ""
        queries = stage_plan(mock_gw, "combo", "What is X?")
        assert queries == ["What is X?"]

    def test_strips_bullets(self):
        mock_gw = MagicMock()
        mock_gw.chat.return_value = "* item one.\n- item two\n  * item three."
        queries = stage_plan(mock_gw, "combo", "Q")
        assert "item one" in queries
        assert "item two" in queries


# ── stage_search ─────────────────────────────────────────────────────────────


class TestStageSearch:
    def test_dedupes(self):
        searcher = OfflineCorpusSearcher(CORPUS)
        docs = stage_search(searcher, ["python", "python language"], k_per_query=3)
        ids = [d.id for d in docs]
        assert len(ids) == len(set(ids))


# ── stage_extract ────────────────────────────────────────────────────────────


class TestStageExtract:
    def test_extracts_snippets(self):
        docs = [
            Document(id="d1", title="D1", text="Python is great. Rust is fast."),
            Document(id="d2", title="D2", text="The cat sat on the mat. Dogs bark."),
        ]
        snips = stage_extract(docs, "python language")
        # d1 has a sentence with "Python" -> snippet
        ids = {s.doc_id for s in snips}
        assert "d1" in ids

    def test_no_overlap_no_snippets(self):
        docs = [Document(id="d1", title="D1", text="Completely unrelated text here.")]
        snips = stage_extract(docs, "python")
        assert snips == []


# ── stage_synthesize ─────────────────────────────────────────────────────────


class TestStageSynthesize:
    def test_with_snippets(self):
        mock_gw = MagicMock()
        mock_gw.chat.return_value = "Python is a programming language [1]."
        snips = [Snippet(doc_id="d1", title="D1", text="Python is a language.")]
        out = stage_synthesize(mock_gw, "c", "what is python?", snips)
        assert "[1]" in out

    def test_no_snippets(self):
        mock_gw = MagicMock()
        out = stage_synthesize(mock_gw, "c", "q", [])
        assert "No evidence" in out
        mock_gw.chat.assert_not_called()


# ── stage_cite ───────────────────────────────────────────────────────────────


class TestStageCite:
    def test_basic_citation(self):
        snips = [
            Snippet(doc_id="d1", title="D1", text="t1"),
            Snippet(doc_id="d2", title="D2", text="t2", url="https://example.com"),
        ]
        out = stage_cite("Hello [1] and [2].", snips)
        assert "[1](#ref-d1)" in out
        assert "[2](https://example.com)" in out

    def test_out_of_range_dropped(self):
        snips = [Snippet(doc_id="d1", title="D1", text="t")]
        out = stage_cite("See [1] and [5].", snips)
        assert "[1]" in out
        assert "[5]" not in out


# ── stage_report ─────────────────────────────────────────────────────────────


class TestStageReport:
    def test_assembles_markdown(self):
        snips = [Snippet(doc_id="d1", title="Doc One", text="Some text.")]
        md = stage_report("What is X?", ["sub-q one", "sub-q two"], snips, "answer here [1]")
        assert "# Research report: What is X?" in md
        assert "## Plan" in md
        assert "sub-q one" in md
        assert "## Answer" in md
        assert "answer here [1]" in md
        assert "## References" in md
        assert "Doc One" in md


# ── run_research ─────────────────────────────────────────────────────────────


class TestRunResearch:
    def test_end_to_end(self):
        mock_gw = MagicMock()
        # First call → plan; second call → synthesis
        mock_gw.chat.side_effect = [
            "python language\npython use",
            "Python is a high-level language [1].",
        ]
        searcher = OfflineCorpusSearcher(CORPUS)
        report = run_research(mock_gw, "c", "What is Python?", searcher)
        assert isinstance(report, ResearchReport)
        assert report.question == "What is Python?"
        assert len(report.plan) >= 1
        assert len(report.documents) > 0
        assert "Research report" in report.markdown

    def test_no_documents(self):
        mock_gw = MagicMock()
        mock_gw.chat.side_effect = [
            "nothing query",
            "should not be called",
        ]
        searcher = OfflineCorpusSearcher({"doc1": "totally unrelated content"})
        report = run_research(mock_gw, "c", "xyzzy foobar", searcher)
        assert report.snippets == []
        assert "No evidence" in report.synthesis


# ── write_report ─────────────────────────────────────────────────────────────


class TestWriteReport:
    def test_writes_file(self, tmp_path):
        report = ResearchReport(
            question="Q",
            plan=["sub"],
            documents=[],
            snippets=[],
            synthesis="ans",
            cited="ans",
            markdown="# Title\n\nbody\n",
        )
        out = write_report(report, tmp_path / "sub" / "out.md")
        assert out.exists()
        assert out.read_text(encoding="utf-8") == "# Title\n\nbody\n"


# ── ResearchReport.to_json ───────────────────────────────────────────────────


class TestResearchReportToJson:
    def test_round_trip(self):
        import json
        report = ResearchReport(
            question="Q",
            plan=["a", "b"],
            documents=[Document(id="d", title="T", text="x")],
            snippets=[Snippet(doc_id="d", title="T", text="x")],
            synthesis="syn",
            cited="cit",
            markdown="md",
        )
        data = json.loads(report.to_json())
        assert data["question"] == "Q"
        assert data["plan"] == ["a", "b"]
        assert len(data["documents"]) == 1
