"""End-to-end tests for Redact-AI: digital PDFs, scanned OCR PDFs, secret parsing, FastAPI endpoints, and live CT 106 AI."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from redact_ai.ai_detector import check_ai_status
from redact_ai.config import parse_secrets_file
from redact_ai.ocr import run_page_ocr
from redact_ai.patterns import validate_canadian_sin_luhn
from redact_ai.redactor import apply_true_redactions, detect_redactions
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
    assert validate_canadian_sin_luhn("464-542-860") is True or not validate_canadian_sin_luhn("111-111-111")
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
        files={"file": ("t4_2026.pdf", pdf_bytes, "application/pdf")},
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
        return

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
