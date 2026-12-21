"""End-to-end tests for Redact-AI: digital PDFs, scanned OCR PDFs, secret parsing, FastAPI endpoints, and live CT 106 AI."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

import redact_ai.redactor as redactor_mod
import redact_ai.server as server_mod

from redact_ai.ai_detector import check_ai_status
from redact_ai.config import parse_secrets_file
from redact_ai.ocr import run_page_ocr
from redact_ai.patterns import validate_canadian_sin_luhn
from redact_ai.redactor import RedactionBox, apply_true_redactions, detect_redactions
from redact_ai.server import app


def _make_digital_tax_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    doc.set_metadata({"author": "Jean Tremblay", "title": "T4 Tax Slip 123-456-789"})
    text = (
        "RELEVE FISCAL 2026 - T4 / RL-1\n"
        "Employe : Jean Tremblay\n"
        "NAS / SIN : 130-692-544\n"
        "US SSN : 123-45-6789\n"
        "Employeur : Corporation Boreale Inc. (123456789RP0001)\n"
        "Courriel : jean.tremblay@example.ca\n"
        "Compte transit : 00123-8945123\n"
        "Revenu brut : 94,500.00 $\n"
    )
    page.insert_text((50, 72), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_scanned_tax_pdf() -> bytes:
    # Render a page to raster PNG, then embed only the PNG into a blank PDF (0 native text)
    src = pymupdf.open()
    p = src.new_page()
    p.insert_text(
        (50, 80),
        "SCANNED TAX DOCUMENT 2026\nName: Marie Gagnon\nSSN: 123-45-6789\nTotal Tax: $18,200.00",
        fontsize=15,
    )
    pix = p.get_pixmap(dpi=200, alpha=False)
    png_bytes = pix.tobytes("png")
    w, h = p.rect.width, p.rect.height
    src.close()

    scan = pymupdf.open()
    sp = scan.new_page(width=w, height=h)
    sp.insert_image(sp.rect, stream=png_bytes)
    raw = scan.tobytes()
    scan.close()
    return raw


def test_secrets_parser_hygiene(tmp_path: Path) -> None:
    good = tmp_path / "good.local"
    good.write_text(
        "# comment\nexport LLAMA35B_API_KEY=\"abc-123_XYZ\"\nBRAVE_API_KEY='tok_99'\n",
        encoding="utf-8",
    )
    parsed = parse_secrets_file(good)
    assert parsed["LLAMA35B_API_KEY"] == "abc-123_XYZ"
    assert parsed["BRAVE_API_KEY"] == "tok_99"

    # Disallowed variable name (e.g. PATH injection) must reject the entire file
    bad_var = tmp_path / "bad_var.local"
    bad_var.write_text("LLAMA35B_API_KEY=abc\nPATH=/tmp/evil\n", encoding="utf-8")
    assert parse_secrets_file(bad_var) == {}

    # Shell command substitution must reject the entire file
    bad_val = tmp_path / "bad_val.local"
    bad_val.write_text('LLAMA35B_API_KEY="$(whoami)"\n', encoding="utf-8")
    assert parse_secrets_file(bad_val) == {}


def test_canadian_sin_luhn() -> None:
    assert validate_canadian_sin_luhn("046-454-286") is False  # starts with 0 (invalid SIN prefix)
    # Standard CRA sample Luhn-valid SIN: 130 692 544 -> 1+6+0+3+9+4+5+8+4 = 40
    assert validate_canadian_sin_luhn("130-692-544") is True
    assert validate_canadian_sin_luhn("130-692-545") is False


def test_true_digital_redaction_and_metadata_scrub() -> None:
    pdf_bytes = _make_digital_tax_pdf()
    report = detect_redactions(
        pdf_bytes,
        exact_terms=["Jean Tremblay"],
        preset_ids=["ssn_nas", "tax_id", "email", "bank_transit"],
        enable_ocr=False,
    )
    matched_texts = {b.text for b in report.boxes}
    assert "Jean Tremblay" in matched_texts
    assert "130-692-544" in matched_texts
    assert "123-45-6789" in matched_texts
    assert "123456789RP0001" in matched_texts
    assert "jean.tremblay@example.ca" in matched_texts
    assert "00123-8945123" in matched_texts

    result = apply_true_redactions(pdf_bytes, report.boxes, scrub_metadata=True, verify=True)
    assert result.verified_clean
    assert result.applied_count == len(report.boxes)

    # Confirm raw bytes and parsed stream no longer contain any redacted secrets or metadata
    assert b"123-45-6789" not in result.pdf_bytes
    assert b"130-692-544" not in result.pdf_bytes
    assert b"Jean Tremblay" not in result.pdf_bytes

    out_doc = pymupdf.open(stream=result.pdf_bytes, filetype="pdf")
    try:
        remaining = out_doc[0].get_text("text")
        assert "94,500.00 $" in remaining
        assert "123-45-6789" not in remaining
        assert not (out_doc.metadata.get("author") or "")
        assert not (out_doc.metadata.get("title") or "")
    finally:
        out_doc.close()


def test_scanned_pdf_ocr_pixel_burn_in() -> None:
    scanned_bytes = _make_scanned_tax_pdf()
    report = detect_redactions(
        scanned_bytes,
        preset_ids=["ssn_nas"],
        exact_terms=["Marie Gagnon"],
        enable_ocr=True,
    )
    assert report.pages[0].used_ocr is True
    assert len(report.boxes) >= 2

    res = apply_true_redactions(scanned_bytes, report.boxes, scrub_metadata=True, verify=True)
    assert res.applied_count >= 2

    # Re-render the sanitized scanned PDF and run RapidOCR again to prove pixels were burned out!
    check_doc = pymupdf.open(stream=res.pdf_bytes, filetype="pdf")
    try:
        pix = check_doc[0].get_pixmap(dpi=200, alpha=False)
        ocr_after = run_page_ocr(pix.tobytes("png"), scale_x=1.0, scale_y=1.0)
        after_text = " ".join(line.text for line in ocr_after)
        assert "123-45-6789" not in after_text
        assert "Marie" not in after_text
        assert "18,200" in after_text
    finally:
        check_doc.close()


def test_fastapi_web_workflow() -> None:
    client = TestClient(app)
    cfg_resp = client.get("/api/config")
    assert cfg_resp.status_code == 200
    assert any(p["id"] == "ssn_nas" for p in cfg_resp.json()["presets"])

    pdf_bytes = _make_digital_tax_pdf()
    up = client.post(
        "/api/upload",
        content=pdf_bytes,
        headers={"Content-Type": "application/pdf", "X-Filename": "t4_2026.pdf"},
    )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]

    img_resp = client.get(f"/api/doc/{doc_id}/page/0/image?dpi=120")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"

    det_resp = client.post(
        f"/api/doc/{doc_id}/detect",
        json={"preset_ids": ["ssn_nas"], "exact_terms": ["Jean Tremblay"], "enable_ocr": False},
    )
    assert det_resp.status_code == 200
    boxes = det_resp.json()["boxes"]
    assert len(boxes) >= 3

    red_resp = client.post(
        f"/api/doc/{doc_id}/redact",
        json={"boxes": boxes, "scrub_metadata": True},
    )
    assert red_resp.status_code == 200
    assert red_resp.headers["X-Verified-Clean"] == "true"
    assert b"123-45-6789" not in red_resp.content

    del_resp = client.delete(f"/api/doc/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["removed"] is True


def test_live_homelab_ai_detection_if_reachable() -> None:
    st = check_ai_status()
    if not st.reachable:
        pytest.skip(f"Homelab llama-server not reachable ({st.host})")

    pdf_bytes = _make_digital_tax_pdf()
    report = detect_redactions(
        pdf_bytes,
        ai_instruction="Redact the employee full name, SSN/NAS numbers, and employer company name",
        enable_ocr=False,
    )
    assert not report.warnings, f"Unexpected AI warnings: {report.warnings}"
    matched = " | ".join(b.text for b in report.boxes)
    assert "Jean Tremblay" in matched
    assert "130-692-544" in matched or "123-45-6789" in matched


# --- Regression tests for review fixes -------------------------------------------------


def _single_page_pdf(text: str, rotation: int = 0) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=12)
    if rotation:
        page.set_rotation(rotation)
    raw = doc.tobytes()
    doc.close()
    return raw


def _page_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc[0].get_text("text")
    finally:
        doc.close()


def _ocr_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        pix = doc[0].get_pixmap(dpi=200, alpha=False)
        return " ".join(line.text for line in run_page_ocr(pix.tobytes("png"), 1.0, 1.0))
    finally:
        doc.close()


def test_longer_match_not_shadowed_by_shorter_term() -> None:
    pdf = _single_page_pdf("Employe : Jean Tremblay")
    report = detect_redactions(
        pdf, exact_terms=["Jean"], regex_patterns=["Jean Tremblay"], enable_ocr=False
    )
    res = apply_true_redactions(pdf, report.boxes)
    assert "Tremblay" not in _page_text(res.pdf_bytes)


def test_rotated_native_page_redaction() -> None:
    pdf = _single_page_pdf("SIN 130-692-544 keep", rotation=90)
    report = detect_redactions(pdf, preset_ids=["ssn_nas"], enable_ocr=False)
    # Boxes are reported in displayed (rotated) page space, matching the rendered preview.
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    expected = doc[0].search_for("130-692-544")[0] * doc[0].rotation_matrix
    doc.close()
    box = report.boxes[0]
    assert abs(box.x0 - expected.x0) < 2 and abs(box.y0 - expected.y0) < 2

    res = apply_true_redactions(pdf, report.boxes)
    out = _page_text(res.pdf_bytes)
    assert "130-692-544" not in out and "keep" in out


def test_rotated_manual_box_redaction() -> None:
    pdf = _single_page_pdf("SIN 130-692-544 keep", rotation=90)
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    vr = doc[0].search_for("130-692-544")[0] * doc[0].rotation_matrix
    doc.close()
    manual = RedactionBox(
        id="m1", page=0, x0=vr.x0 - 1, y0=vr.y0 - 1, x1=vr.x1 + 1, y1=vr.y1 + 1,
        text="[Manual Box]", category="Manual", source="manual",
    )
    res = apply_true_redactions(pdf, [manual])
    assert "130-692-544" not in _page_text(res.pdf_bytes)
    assert res.unverified_pages == [0]


def test_rotated_scanned_page_ocr_redaction() -> None:
    src = pymupdf.open()
    sp = src.new_page()
    sp.insert_text((50, 80), "Name: Marie Gagnon\nTotal: 18,200.00", fontsize=15)
    png = sp.get_pixmap(dpi=200, alpha=False).tobytes("png")
    w, h = sp.rect.width, sp.rect.height
    src.close()
    scan = pymupdf.open()
    page = scan.new_page(width=w, height=h)
    page.insert_image(page.rect, stream=png)
    page.set_rotation(90)
    pdf = scan.tobytes()
    scan.close()

    report = detect_redactions(pdf, exact_terms=["Marie Gagnon"], enable_ocr=True)
    res = apply_true_redactions(pdf, report.boxes)
    after = _ocr_text(res.pdf_bytes)
    assert "Marie" not in after
    assert "18,200" in after


def test_line_wrapped_match_is_redacted() -> None:
    pdf = _single_page_pdf("NAS : 130 692\n544 end")
    report = detect_redactions(pdf, preset_ids=["ssn_nas"], enable_ocr=False)
    assert report.boxes, report.warnings
    res = apply_true_redactions(pdf, report.boxes)
    out = _page_text(res.pdf_bytes)
    assert "692" not in out and "544" not in out and "end" in out


def test_form_field_values_are_redacted() -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    for name, value, y in (("sin", "130-692-544", 45), ("city", "Montreal", 80)):
        widget = pymupdf.Widget()
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.field_name = name
        widget.rect = pymupdf.Rect(90, y, 250, y + 20)
        widget.field_value = value
        page.add_widget(widget)
    pdf = doc.tobytes()
    doc.close()

    report = detect_redactions(pdf, preset_ids=["ssn_nas"], enable_ocr=False)
    for scrub in (False, True):
        res = apply_true_redactions(pdf, report.boxes, scrub_metadata=scrub)
        assert b"130-692-544" not in res.pdf_bytes
        assert res.verified_clean
        # Non-sensitive field values are kept (no blanket form reset).
        assert "Montreal" in _page_text(res.pdf_bytes)


def test_verification_uses_matched_text_not_typed_term() -> None:
    pdf = _single_page_pdf("Name: JEAN TREMBLAY")
    report = detect_redactions(pdf, exact_terms=["jean tremblay"], enable_ocr=False)
    assert [b.text for b in report.boxes] == ["JEAN TREMBLAY"]

    # A box that misses the text must be reported as a leak.
    report.boxes[0].x0, report.boxes[0].x1 = 400.0, 450.0
    res = apply_true_redactions(pdf, report.boxes)
    assert not res.verified_clean


def test_disabled_duplicate_is_not_a_false_leak() -> None:
    pdf = _single_page_pdf("SIN 130-692-544\nagain 130-692-544")
    report = detect_redactions(pdf, preset_ids=["ssn_nas"], enable_ocr=False)
    assert len(report.boxes) == 2
    report.boxes[1].enabled = False
    res = apply_true_redactions(pdf, report.boxes)
    assert res.verified_clean, res.remaining_leaks


def test_redaction_keeps_enclosing_form_frame() -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(30, 30, 560, 800), color=(0, 0, 0), width=1)
    page.insert_text((50, 72), "SIN 130-692-544", fontsize=12)
    pdf = doc.tobytes()
    doc.close()

    report = detect_redactions(pdf, preset_ids=["ssn_nas"], enable_ocr=False)
    res = apply_true_redactions(pdf, report.boxes)
    out = pymupdf.open(stream=res.pdf_bytes, filetype="pdf")
    try:
        frames = [d for d in out[0].get_drawings() if d["rect"].width > 500]
        assert frames, "page frame was removed by redaction"
    finally:
        out.close()


def test_ai_truncation_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redactor_mod, "extract_sensitive_terms_with_ai", lambda *a, **k: ([], True))
    report = detect_redactions(_single_page_pdf("hello"), ai_instruction="names", enable_ocr=False)
    assert any("truncated" in w for w in report.warnings)


def _upload(client: TestClient, pdf: bytes) -> str:
    resp = client.post("/api/upload", content=pdf, headers={"Content-Type": "application/pdf"})
    assert resp.status_code == 200, resp.text
    return resp.json()["doc_id"]


def test_detect_ignores_client_supplied_llama_host(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_hosts: list[str] = []

    def fake_ai(page_texts, instruction, config=None, timeout=90.0):
        seen_hosts.append(config.host)
        return [], False

    monkeypatch.setattr(redactor_mod, "extract_sensitive_terms_with_ai", fake_ai)
    client = TestClient(server_mod.app)
    doc_id = _upload(client, _single_page_pdf("hello"))
    resp = client.post(
        f"/api/doc/{doc_id}/detect",
        json={"ai_instruction": "names", "llama_host": "attacker.example:80", "enable_ocr": False},
    )
    assert resp.status_code == 200
    assert seen_hosts and "attacker" not in seen_hosts[0]


def test_upload_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_mod, "MAX_UPLOAD_BYTES", 100)
    client = TestClient(server_mod.app)
    resp = client.post("/api/upload", content=b"%PDF-" + b"0" * 200, headers={"Content-Type": "application/pdf"})
    assert resp.status_code == 413


def test_redact_endpoint_refuses_leaky_output() -> None:
    client = TestClient(server_mod.app)
    doc_id = _upload(client, _single_page_pdf("SIN 130-692-544"))
    box = {
        "id": "b1", "page": 0, "x0": 400, "y0": 400, "x1": 450, "y1": 420,
        "text": "130-692-544", "category": "Preset", "source": "preset",
    }
    resp = client.post(f"/api/doc/{doc_id}/redact", json={"boxes": [box]})
    assert resp.status_code == 409
    assert resp.json()["leaks"]
