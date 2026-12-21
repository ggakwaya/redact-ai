"""Core PDF analysis, bounding-box localization, true sanitization, and post-redaction verification."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field

import pymupdf

from .ai_detector import extract_sensitive_terms_with_ai
from .config import HomelabAIConfig
from .ocr import OCRLineBox, locate_substring_in_ocr_lines, run_page_ocr
from .patterns import find_preset_matches


@dataclass
class RedactionBox:
    """A redaction area in displayed-page coordinates (``page.rect`` space, rotation applied)."""

    id: str
    page: int  # 0-based page index
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    category: str
    source: str  # "exact" | "regex" | "preset" | "ai" | "manual"
    enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageSummary:
    page: int
    width: float
    height: float
    has_native_text: bool
    used_ocr: bool
    char_count: int


@dataclass
class DetectionReport:
    pages: list[PageSummary]
    boxes: list[RedactionBox]
    warnings: list[str] = field(default_factory=list)


@dataclass
class RedactionResult:
    pdf_bytes: bytes
    applied_count: int
    pages_touched: int
    verified_clean: bool
    remaining_leaks: list[str]
    unverified_pages: list[int] = field(default_factory=list)  # 0-based; OCR/manual boxes can't be text-checked


def _box_contained_in(inner: RedactionBox, outer: RedactionBox, thresh: float = 0.80) -> bool:
    """True if at least `thresh` of `inner`'s area lies inside `outer` (so `outer` already covers it)."""
    if inner.page != outer.page:
        return False
    ix0, iy0 = max(inner.x0, outer.x0), max(inner.y0, outer.y0)
    ix1, iy1 = min(inner.x1, outer.x1), min(inner.y1, outer.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_inner = max((inner.x1 - inner.x0) * (inner.y1 - inner.y0), 1e-6)
    return (inter / area_inner) >= thresh


def _image_coverage(page: pymupdf.Page) -> float:
    """Fraction of the page area covered by embedded images (overlaps counted once per image)."""
    page_area = max(page.rect.width * page.rect.height, 1e-6)
    covered = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            covered += r.width * r.height
    return min(covered / page_area, 1.0)


def extract_document_layers(
    doc: pymupdf.Document,
    enable_ocr: bool = True,
    ocr_dpi: int = 200,
) -> tuple[list[PageSummary], dict[int, str], dict[int, list[OCRLineBox]]]:
    """Extract native text per page and run RapidOCR on scanned/image pages if enabled."""
    summaries: list[PageSummary] = []
    page_texts: dict[int, str] = {}
    ocr_cache: dict[int, list[OCRLineBox]] = {}

    for idx in range(len(doc)):
        page = doc[idx]
        rect = page.rect
        native_text = page.get_text("text") or ""
        has_native = len(native_text.strip()) > 0

        used_ocr = False
        combined_text = native_text

        # Run OCR if the page has no selectable text, or if images cover enough of it to hold
        # scanned content (e.g. a typed header above a scanned slip).
        if enable_ocr and (not has_native or _image_coverage(page) >= 0.2):
            pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
            scale_x = rect.width / max(pix.width, 1)
            scale_y = rect.height / max(pix.height, 1)
            ocr_lines = run_page_ocr(pix.tobytes("png"), scale_x=scale_x, scale_y=scale_y)
            if ocr_lines:
                used_ocr = True
                ocr_cache[idx] = ocr_lines
                ocr_text = "\n".join(line.text for line in ocr_lines)
                combined_text = f"{native_text}\n{ocr_text}".strip() if has_native else ocr_text

        page_texts[idx] = combined_text
        summaries.append(
            PageSummary(
                page=idx,
                width=round(rect.width, 2),
                height=round(rect.height, 2),
                has_native_text=has_native,
                used_ocr=used_ocr,
                char_count=len(combined_text),
            )
        )

    return summaries, page_texts, ocr_cache


def _locate_term_on_page(
    page: pymupdf.Page,
    page_idx: int,
    term: str,
    category: str,
    source: str,
    case_sensitive: bool,
    ocr_lines: list[OCRLineBox] | None,
    pad: float = 1.0,
) -> list[RedactionBox]:
    found: list[RedactionBox] = []
    if not term or not term.strip():
        return found

    # PyMuPDF search_for is case-insensitive; it returns one rect per line for a match that
    # wraps, and returns unrotated page coordinates (converted to displayed coordinates below).
    for r in page.search_for(term):
        # Record the text actually on the page (not the typed term) so verification checks it.
        clip_txt = " ".join((page.get_text("text", clip=r) or "").split())
        idx = clip_txt.lower().find(term.lower())
        if idx >= 0:
            matched = clip_txt[idx : idx + len(term)]
            if case_sensitive and matched != term:
                continue
        else:
            # One line of a wrapped match: only a fragment of the term is in this rect.
            matched = clip_txt or term
        vr = r * page.rotation_matrix
        found.append(
            RedactionBox(
                id=uuid.uuid4().hex[:10],
                page=page_idx,
                x0=round(max(0.0, vr.x0 - pad), 2),
                y0=round(max(0.0, vr.y0 - pad), 2),
                x1=round(min(page.rect.width, vr.x1 + pad), 2),
                y1=round(min(page.rect.height, vr.y1 + pad), 2),
                text=matched,
                category=category,
                source=source,
            )
        )

    if ocr_lines:
        for x0, y0, x1, y1, matched_txt in locate_substring_in_ocr_lines(
            ocr_lines, term, case_sensitive=case_sensitive
        ):
            found.append(
                RedactionBox(
                    id=uuid.uuid4().hex[:10],
                    page=page_idx,
                    x0=round(max(0.0, x0 - pad), 2),
                    y0=round(max(0.0, y0 - pad), 2),
                    x1=round(min(page.rect.width, x1 + pad), 2),
                    y1=round(min(page.rect.height, y1 + pad), 2),
                    text=matched_txt,
                    category=category,
                    source=f"{source}+ocr" if not source.endswith("+ocr") else source,
                )
            )

    return found


def detect_redactions(
    pdf_bytes: bytes,
    exact_terms: list[str] | None = None,
    regex_patterns: list[str] | None = None,
    preset_ids: list[str] | None = None,
    ai_instruction: str | None = None,
    case_sensitive: bool = False,
    enable_ocr: bool = True,
    ai_config: HomelabAIConfig | None = None,
) -> DetectionReport:
    """Analyze a PDF and return precise bounding boxes across exact, regex, presets, OCR, and AI."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    warnings: list[str] = []
    try:
        summaries, page_texts, ocr_cache = extract_document_layers(doc, enable_ocr=enable_ocr)

        # (term, category, source, is_case_sensitive)
        targets: list[tuple[str, str, str, bool]] = []

        for t in exact_terms or []:
            clean = t.strip()
            if clean:
                targets.append((clean, "Exact Text", "exact", case_sensitive))

        for pat in regex_patterns or []:
            clean_pat = pat.strip()
            if not clean_pat:
                continue
            try:
                rx = re.compile(clean_pat, 0 if case_sensitive else re.IGNORECASE)
            except re.error as exc:
                warnings.append(f"Invalid custom regex '{clean_pat}': {exc}")
                continue
            for txt in page_texts.values():
                for m in rx.finditer(txt):
                    val = m.group(0).strip()
                    if val:
                        targets.append((val, f"Regex ({clean_pat})", "regex", True))

        if preset_ids:
            for txt in page_texts.values():
                for label, val in find_preset_matches(txt, preset_ids):
                    targets.append((val, label, "preset", True))

        if ai_instruction and ai_instruction.strip():
            try:
                ai_matches, ai_truncated = extract_sensitive_terms_with_ai(
                    list(page_texts.items()),
                    instruction=ai_instruction.strip(),
                    config=ai_config,
                )
                if ai_truncated:
                    warnings.append(
                        "AI input was truncated (document text too long); later pages were not "
                        "scanned by AI; use presets/exact text for them."
                    )
                for cat, val in ai_matches:
                    targets.append((val, f"AI: {cat}", "ai", False))
            except Exception as exc:
                warnings.append(f"AI detection error: {exc}")

        # Deduplicate target tuples while preserving discovery order. Whitespace is collapsed
        # because page text joins wrapped lines with "\n", which search_for matches as a space.
        unique_targets: list[tuple[str, str, str, bool]] = []
        seen_terms: set[tuple[str, bool]] = set()
        for term, cat, src, cs in targets:
            term = " ".join(term.split())
            key = (term if cs else term.lower(), cs)
            if key not in seen_terms:
                seen_terms.add(key)
                unique_targets.append((term, cat, src, cs))

        all_boxes: list[RedactionBox] = []
        located: set[tuple[str, bool]] = set()
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            ocr_lines = ocr_cache.get(page_idx)
            for term, cat, src, cs in unique_targets:
                candidates = _locate_term_on_page(
                    page=page,
                    page_idx=page_idx,
                    term=term,
                    category=cat,
                    source=src,
                    case_sensitive=cs,
                    ocr_lines=ocr_lines,
                )
                if candidates:
                    located.add((term, cs))
                for c in candidates:
                    # Skip only if an existing box already covers c; drop existing boxes c covers,
                    # so a short term found first never shadows a longer match.
                    if any(_box_contained_in(c, existing) for existing in all_boxes):
                        continue
                    all_boxes = [b for b in all_boxes if not _box_contained_in(b, c)]
                    all_boxes.append(c)

        for term, cat, src, cs in unique_targets:
            if (term, cs) not in located:
                warnings.append(
                    f"{cat}: '{term}' was found in the document text but could not be located "
                    "on the page; redact it manually."
                )

        all_boxes.sort(key=lambda b: (b.page, round(b.y0, 1), round(b.x0, 1)))
        return DetectionReport(pages=summaries, boxes=all_boxes, warnings=warnings)
    finally:
        doc.close()


def apply_true_redactions(
    pdf_bytes: bytes,
    boxes: list[RedactionBox],
    fill_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scrub_metadata: bool = True,
    verify: bool = True,
) -> RedactionResult:
    """Permanently delete text glyphs, burn pixels into embedded images, scrub metadata, and verify."""
    active_boxes = [b for b in boxes if b.enabled]
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        # Turn form-field widgets into ordinary page content so redaction removes their values
        # (apply_redactions does not touch widgets).
        doc.bake(annots=False, widgets=True)

        by_page: dict[int, list[RedactionBox]] = {}
        for b in active_boxes:
            if 0 <= b.page < len(doc):
                by_page.setdefault(b.page, []).append(b)

        applied = 0
        for page_idx, pboxes in by_page.items():
            page = doc[page_idx]
            for b in pboxes:
                # Boxes are in displayed coordinates; redaction uses unrotated page coordinates.
                rect = pymupdf.Rect(b.x0, b.y0, b.x1, b.y1) * page.derotation_matrix
                if rect.is_empty or rect.is_infinite:
                    continue
                page.add_redact_annot(rect, fill=fill_rgb)
                applied += 1

            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )

        if scrub_metadata:
            doc.scrub(
                attached_files=True,
                clean_pages=True,
                embedded_files=True,
                hidden_text=True,
                javascript=True,
                metadata=True,
                redactions=True,
                redact_images=0,
                remove_links=False,
                reset_fields=True,
                reset_responses=True,
                thumbnails=True,
                xml_metadata=True,
            )
            doc.set_metadata({})

        sanitized = doc.tobytes(garbage=4, clean=True, deflate=True)
    finally:
        doc.close()

    leaks: list[str] = []
    if verify and active_boxes:
        leaks = verify_redacted_pdf(sanitized, boxes)

    return RedactionResult(
        pdf_bytes=sanitized,
        applied_count=applied,
        pages_touched=len(by_page),
        verified_clean=(len(leaks) == 0),
        remaining_leaks=leaks,
        unverified_pages=sorted(
            {b.page for b in active_boxes if b.source == "manual" or b.source.endswith("+ocr")}
        ),
    )


def verify_redacted_pdf(sanitized_bytes: bytes, redacted_boxes: list[RedactionBox]) -> list[str]:
    """Re-open sanitized PDF and check that redacted strings no longer exist on their redacted pages.

    Text-layer check only: manual and OCR (image) boxes cannot be verified this way.
    """
    # Terms the user deliberately kept (a disabled box) on a page are expected to remain there.
    kept: set[tuple[int, str]] = {
        (b.page, " ".join(b.text.split())) for b in redacted_boxes if not b.enabled and b.text
    }
    terms_by_page: dict[int, set[str]] = {}
    for b in redacted_boxes:
        term = " ".join(b.text.split()) if b.text else ""
        if (
            b.enabled
            and len(term) >= 4
            and b.source != "manual"
            and not b.source.endswith("+ocr")
            and (b.page, term) not in kept
        ):
            terms_by_page.setdefault(b.page, set()).add(term)

    leaks: list[str] = []
    check_doc = pymupdf.open(stream=sanitized_bytes, filetype="pdf")
    try:
        for page_idx, terms in terms_by_page.items():
            if page_idx >= len(check_doc):
                continue
            remaining_text = " ".join((check_doc[page_idx].get_text("text") or "").split())
            for term in terms:
                if term in remaining_text:
                    leaks.append(f"Page {page_idx + 1}: '{term}' still found in text stream")
    finally:
        check_doc.close()
    return leaks


def render_page_png(pdf_bytes: bytes, page_idx: int, dpi: int = 150) -> tuple[bytes, float, float]:
    """Render a PDF page to PNG bytes and return (png_bytes, pdf_width_pts, pdf_height_pts)."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_idx < 0 or page_idx >= len(doc):
            raise IndexError(f"Page index {page_idx} out of range (0..{len(doc) - 1})")
        page = doc[page_idx]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png"), page.rect.width, page.rect.height
    finally:
        doc.close()
