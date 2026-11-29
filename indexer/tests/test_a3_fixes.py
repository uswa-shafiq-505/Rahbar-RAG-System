from pipeline.verify import _doc_family, file_completeness_issue


def test_markdown_without_front_matter_is_incomplete(tmp_path):
    p = tmp_path / "scrap.md"
    p.write_text("Remember the gala on Friday.\n", encoding="utf-8")
    assert "missing required metadata" in file_completeness_issue(p)


def test_markdown_truncated_mid_sentence(tmp_path):
    p = tmp_path / "circ.md"
    p.write_text("---\nsource: circ.md\ndoc_version: 2026\n---\n## 1. Notice\n\nMarked absent for the whole mon", encoding="utf-8")
    assert "truncated" in file_completeness_issue(p)


def test_complete_markdown_passes(tmp_path):
    p = tmp_path / "ok.md"
    p.write_text("---\nsource: ok.md\ndoc_version: 2026\n---\n## 1. Notice\n\nAll students must attend.\n", encoding="utf-8")
    assert file_completeness_issue(p) is None


def test_pdf_is_not_checked(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(b"%PDF-1.4")
    assert file_completeness_issue(p) is None


def test_year_versions_of_markdown_share_a_family():
    assert _doc_family("fees-2026.md", "Fee Schedule (Fall 2026)") == _doc_family("fees-2027.md", "Fee Schedule (Fall 2027)")


def test_annual_reports_stay_separate_documents():
    assert _doc_family("annual-report-2019-20.pdf", "annual-report-2019-20") != _doc_family("annual-report-2023-24.pdf", "annual-report-2023-24")
