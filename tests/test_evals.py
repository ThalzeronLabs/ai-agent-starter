from pathlib import Path

import pytest

from agent_starter.evals import (
    EvalCase,
    extract_citations,
    load_cases,
    main,
    run_eval,
    score_case,
)
from agent_starter.fakes import ExtractiveClient, parse_search_output
from agent_starter.retrieval import BM25Index
from agent_starter.tools import search_docs_impl

ROOT = Path(__file__).resolve().parents[1]
INDEX = BM25Index.from_folder(ROOT / "docs-example")
CASES = load_cases(ROOT / "evals" / "cases.jsonl")
CASE = EvalCase("t", "Where is data stored?", ["security.md#2"], ["Frankfurt"])


def test_selected_cases_and_markdown(capsys):
    import json

    args = ["--cases", str(ROOT / "evals/cases.jsonl"), "--docs", str(ROOT / "docs-example")]
    selected = CASES[0].id
    assert main([*args, "--only", selected, "--json", "--min-recall", "0", "--min-precision", "0"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [result["id"] for result in report["results"]] == [selected]
    assert report["summary"]["cases"] == 1
    main([*args, "--only", selected, "--markdown"])
    assert "| case | pass | mode | P | R | cited |" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main([*args, "--only", "unknown"])
    assert error.value.code == 2
    assert "Valid IDs:" in capsys.readouterr().err


# --- the case file itself --------------------------------------------------------------------------------------


def test_case_file_is_well_formed():
    assert len(CASES) >= 10
    assert len({c.id for c in CASES}) == len(CASES)
    assert any(not c.expected_citations for c in CASES), "keep at least one not-covered case"


def test_every_expected_citation_exists_and_contains_its_facts():
    chunks = {c.ref: c for c in INDEX.chunks}
    for case in CASES:
        for ref in case.expected_citations:
            assert ref in chunks, f"{case.id}: {ref} is not a chunk of docs-example"
        cited_text = " ".join(chunks[ref].text.lower() for ref in case.expected_citations)
        for fact in case.expected_facts:
            assert fact.lower() in cited_text, f"{case.id}: {fact!r} is not in {case.expected_citations}"


def test_portuguese_cases_cite_real_passages_with_their_facts():
    cases = load_cases(ROOT / "evals" / "cases.pt.jsonl")
    assert len(cases) >= 4 and all(c.id.startswith("pt-") for c in cases)
    chunks = {c.ref: c for c in INDEX.chunks}
    for case in cases:
        for ref in case.expected_citations:
            assert ref in chunks, f"{case.id}: {ref} is not a chunk of docs-example"
        cited_text = " ".join(chunks[ref].text.lower() for ref in case.expected_citations)
        for fact in case.expected_facts:
            assert fact.lower() in cited_text, f"{case.id}: {fact!r} is not in {case.expected_citations}"


def test_invalid_case_lines_are_reported_with_their_position(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "a", "question": "q", "expected_citations": []}\n{"oops": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cases.jsonl:2"):
        load_cases(path)


# --- scoring ---------------------------------------------------------------------------------------------------


def test_extract_citations_dedupes_and_keeps_order():
    answer = "A [b.md#2] and [a.md#0], again [b.md#2]. Not a tag: [note] or [x.md#y]."
    assert extract_citations(answer) == ["b.md#2", "a.md#0"]


def test_a_correct_cited_answer_passes():
    result = score_case(CASE, "Data lives in Frankfurt [security.md#2].", INDEX)
    assert (result.precision, result.recall, result.valid, result.supported, result.facts) == (1, 1, True, True, 1)
    assert result.passed


def test_citing_the_wrong_passage_is_not_supported():
    result = score_case(CASE, "Data lives in Frankfurt [security.md#0].", INDEX)
    assert result.recall == 0 and not result.supported and not result.passed


def test_invented_citations_are_invalid():
    result = score_case(CASE, "Frankfurt [security.md#2] [made-up.md#9].", INDEX)
    assert result.recall == 1 and result.precision == 0.5 and not result.valid and not result.passed


def test_missing_facts_fail_even_with_the_right_citation():
    result = score_case(CASE, "It is in Europe [security.md#2].", INDEX)
    assert result.facts == 0 and not result.passed


def test_not_covered_cases_must_cite_nothing():
    case = EvalCase("n", "Dark mode?", [], [])
    assert score_case(case, "The documents do not cover this.", INDEX).passed
    assert not score_case(case, "Yes [plans.md#0].", INDEX).passed


# --- the offline fake and the full run -------------------------------------------------------------------------


def test_search_output_round_trips_through_the_parser():
    passages = parse_search_output(search_docs_impl(INDEX, "students discount"))
    assert passages[0]["ref"] == "plans.md#4" and passages[0]["heading"] == "Discounts"
    assert passages[0]["score"] >= passages[-1]["score"]
    assert parse_search_output(search_docs_impl(INDEX, "submarine")) == []


def test_offline_eval_meets_the_ci_thresholds():
    summary = run_eval(CASES, INDEX, ExtractiveClient()).summary
    assert summary["valid_citations"] == 1.0
    assert summary["citation_recall"] >= 0.9
    assert summary["citation_precision"] >= 0.8
    assert summary["supported"] >= 0.9


def test_offline_eval_is_identical_with_streaming():
    plain = run_eval(CASES, INDEX, ExtractiveClient())
    streamed = run_eval(CASES, INDEX, ExtractiveClient(), stream=True)
    assert [r.answer for r in plain.results] == [r.answer for r in streamed.results]


def test_eval_cli_exit_codes(capsys):
    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example")]
    assert main(args) == 0
    assert "citation_recall" in capsys.readouterr().out
    assert main([*args, "--min-recall", "1.01"]) == 1
    assert "Below threshold" in capsys.readouterr().err
    assert main([*args, "--json"]) == 0
    assert '"summary"' in capsys.readouterr().out


# --- native citations: verifiable, claim by claim ----------------------------------------------------------------

from agent_starter.citations import AnswerPart, Citation  # noqa: E402

MONTHLY = EvalCase("monthly", "Are monthly plans refunded within 14 days?", ["refunds.md#1"], ["14 days"])
NOT_REFUNDED = "Monthly plans are not refunded, because you can cancel before the next charge."
WINDOW_TEXT = "Annual plans can be refunded in full within 14 days of purchase or renewal."


def test_a_claim_that_contradicts_its_own_citation_is_caught_only_by_native_citations():
    claim = "Monthly plans are refunded within 14 days"
    # Typed tag: the tag names the right chunk and "14 days" is somewhere in it, so the old check lets it pass.
    tagged = score_case(MONTHLY, f"{claim} [refunds.md#1].", INDEX)
    assert tagged.mode == "tags" and tagged.supported and tagged.passed
    # Native citation: the API says which sentence backs the claim, and that sentence does not say "14 days".
    parts = [AnswerPart(claim, (Citation("refunds.md#1", "Refund window", NOT_REFUNDED),)), AnswerPart(".")]
    native = score_case(MONTHLY, claim + ".", INDEX, parts)
    assert native.mode == "native" and native.valid and native.supported
    assert not native.grounded and not native.passed


def test_a_claim_quoted_by_its_own_citation_is_grounded():
    parts = [AnswerPart("Annual plans: within 14 days", (Citation("refunds.md#1", "Refund window", WINDOW_TEXT),))]
    result = score_case(MONTHLY, parts[0].text, INDEX, parts)
    assert result.grounded and result.passed


def test_a_quote_the_document_does_not_contain_is_invalid():
    fake_quote = Citation("refunds.md#1", "Refund window", "Monthly plans are refunded within 14 days.")
    result = score_case(MONTHLY, "Within 14 days.", INDEX, [AnswerPart("Within 14 days.", (fake_quote,))])
    assert not result.valid and not result.passed


def test_the_offline_run_passes_every_case_with_native_citations():
    report = run_eval(CASES, INDEX, ExtractiveClient())
    assert report.summary["pass_rate"] == 1.0
    assert report.summary["grounded"] == 1.0
    assert {r.mode for r in report.results if r.expected_citations} == {"native"}
    assert report.failed_not_covered == []


def test_the_fake_says_not_covered_when_no_passage_covers_the_question():
    from agent_starter.agent import ask
    from agent_starter.fakes import NOT_COVERED

    result = ask("Is there a dark mode in the iOS app?", INDEX, client=ExtractiveClient())
    assert result.answer == NOT_COVERED and result.citations == []


def test_a_not_covered_case_that_cites_fails_the_run_whatever_the_thresholds(monkeypatch, capsys):
    import agent_starter.fakes as fakes

    # A "model" that never declines: it cites the best lexical match even for questions the docs don't cover.
    monkeypatch.setattr(fakes, "ExtractiveClient", lambda: ExtractiveClient(min_coverage=0.0))
    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example")]
    zero = ["--min-recall", "0", "--min-precision", "0", "--min-supported", "0", "--min-grounded", "0"]
    assert main([*args, *zero]) == 1
    assert "not-covered cases cited something: not-covered-dark-mode" in capsys.readouterr().err


def test_min_pass_rate_is_enforced(capsys):
    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example")]
    assert main([*args, "--min-pass-rate", "1.0"]) == 0
    capsys.readouterr()


# --- the typed-tag fallback must not hide a regression ----------------------------------------------------------


import anthropic as _anthropic  # noqa: E402

_REAL_ANTHROPIC = _anthropic.Anthropic


def _real_sdk_client(final_text):
    """The real Anthropic SDK with a local mock of the HTTP API: it searches once, then answers `final_text`
    with no native citations. No network and no credential are used."""
    import json as _json

    import anthropic
    import httpx2

    usage = {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}

    def handler(request):
        body = _json.loads(request.content)
        answered = any(isinstance(block, dict) and block.get("type") == "tool_result"
                       for message in body["messages"] if isinstance(message.get("content"), list)
                       for block in message["content"])
        content = ([{"type": "text", "text": final_text}] if answered else
                   [{"type": "tool_use", "id": "toolu_1", "name": "search_docs", "input": {"query": "data"}}])
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": "end_turn" if answered else "tool_use", "stop_sequence": None, "usage": usage})

    transport = httpx2.MockTransport(handler)
    return _REAL_ANTHROPIC(api_key="offline-placeholder", max_retries=0,
                           http_client=anthropic.DefaultHttpxClient(transport=transport))


def _live_main(monkeypatch, final_text, *extra):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: _real_sdk_client(final_text))
    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example"),
            "--only", "data-location", "--live"]
    return main([*args, *extra])


def test_a_real_client_answering_with_typed_tags_fails_the_run(monkeypatch, capsys):
    tagged = "Data is stored in the European Union (Frankfurt) by default [security.md#2]."
    assert _live_main(monkeypatch, tagged) == 1
    out, err = capsys.readouterr()
    assert "Live run: claude-opus-5-5" in out and " tags " in out
    assert "answered without native citations: data-location" in err
    # The fallback still scores it when asked to, and then this answer is fine.
    assert _live_main(monkeypatch, tagged, "--allow-tags") == 0


def test_a_real_client_answering_without_any_citation_fails_the_run(monkeypatch, capsys):
    assert _live_main(monkeypatch, "It is stored in Frankfurt.") == 1
    assert "answered without native citations: data-location" in capsys.readouterr().err


def test_an_offline_client_that_falls_back_to_tags_fails_too(monkeypatch, capsys):
    import agent_starter.fakes as fakes
    from agent_starter.fakes import ScriptedClient, message, text_block

    answer = message(text_block("Data is stored in the European Union (Frankfurt) by default [security.md#2]."))
    monkeypatch.setattr(fakes, "ExtractiveClient", lambda: ScriptedClient([answer]))
    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example"), "--only", "data-location"]
    assert main(args) == 1
    assert "answered without native citations" in capsys.readouterr().err


def test_the_offline_report_is_labelled_a_pipeline_baseline(capsys):
    import json as _json

    args = ["--cases", str(ROOT / "evals" / "cases.jsonl"), "--docs", str(ROOT / "docs-example")]
    assert main(args) == 0
    assert capsys.readouterr().out.startswith("Pipeline baseline (offline stand-in, not a score of the agent)")
    assert main([*args, "--json"]) == 0
    assert _json.loads(capsys.readouterr().out)["kind"] == "pipeline-baseline"


def test_eval_forwards_embeddings_model_override(monkeypatch):
    from agent_starter import evals
    from agent_starter.retrieval import BM25Index

    calls = []

    def build(folder, kind, **kwargs):
        calls.append((folder, kind, kwargs))
        return BM25Index.from_folder(folder, max_chars=kwargs["max_chars"])

    monkeypatch.setattr(evals, "build_retriever", build)
    docs = str(ROOT / "docs-example")
    assert main(["--docs", docs, "--retriever", "embeddings", "--embedding-model", "test/multilingual"]) == 0
    assert calls == [(docs, "embeddings", {"max_chars": 900, "model_name": "test/multilingual"})]
