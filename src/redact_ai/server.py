"""FastAPI local & LAN web server for interactive PDF redaction with visual box editing."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pymupdf
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .ai_detector import check_ai_status
from .config import load_homelab_ai_config
from .patterns import PRESETS
from .redactor import (
    PageSummary,
    RedactionBox,
    apply_true_redactions,
    detect_redactions,
    render_page_png,
)

STATIC_DIR = Path(__file__).parent / "static"
SESSION_TTL_SECONDS = 3600  # In-memory only, auto-purged after 1h (zero disk leak of sensitive PDFs)
MAX_SESSIONS = 25


@dataclass
class DocumentSession:
    doc_id: str
    filename: str
    pdf_bytes: bytes
    page_count: int
    pages: list[dict[str, Any]]
    created_at: float = field(default_factory=time.time)
    boxes: list[RedactionBox] = field(default_factory=list)


_SESSIONS_LOCK = threading.Lock()
_SESSIONS: dict[str, DocumentSession] = {}


def _purge_expired_sessions() -> None:
    now = time.time()
    expired = [k for k, v in _SESSIONS.items() if now - v.created_at > SESSION_TTL_SECONDS]
    for k in expired:
        _SESSIONS.pop(k, None)
    while len(_SESSIONS) > MAX_SESSIONS:
        oldest_key = min(_SESSIONS, key=lambda k: _SESSIONS[k].created_at)
        _SESSIONS.pop(oldest_key, None)


def _get_session(doc_id: str) -> DocumentSession:
    with _SESSIONS_LOCK:
        _purge_expired_sessions()
        sess = _SESSIONS.get(doc_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Document session expired or not found.")
        sess.created_at = time.time()
        return sess


class DetectRequest(BaseModel):
    exact_terms: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    preset_ids: list[str] = Field(default_factory=list)
    ai_instruction: str | None = None
    case_sensitive: bool = False
    enable_ocr: bool = True
    append_existing: bool = True
    llama_host: str | None = None


class BoxPayload(BaseModel):
    id: str
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str = ""
    category: str = "Manual"
    source: str = "manual"
    enabled: bool = True


class ApplyRequest(BaseModel):
    boxes: list[BoxPayload]
    scrub_metadata: bool = True
    fill_color: str = "#000000"


def _hex_to_rgb_float(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.0, 0.0, 0.0)


app = FastAPI(
    title="Redact-AI",
    description="Local & Homelab True PDF Redactor (in-memory, zero persistence)",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    cfg = load_homelab_ai_config()
    status = check_ai_status(cfg)
    return {
        "presets": [
            {"id": p.id, "label": p.label, "description": p.description}
            for p in PRESETS.values()
        ],
        "ai": {
            "reachable": status.reachable,
            "host": status.host,
            "model": status.model,
            "error": status.error,
        },
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) < 10:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        doc = pymupdf.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

    try:
        if doc.needs_pass:
            raise HTTPException(status_code=400, detail="Password-encrypted PDFs must be unlocked first.")
        pages = []
        for idx in range(len(doc)):
            p = doc[idx]
            txt = p.get_text("text") or ""
            pages.append(
                asdict(
                    PageSummary(
                        page=idx,
                        width=round(p.rect.width, 2),
                        height=round(p.rect.height, 2),
                        has_native_text=len(txt.strip()) > 0,
                        used_ocr=False,
                        char_count=len(txt),
                    )
                )
            )
        page_count = len(doc)
    finally:
        doc.close()

    doc_id = uuid.uuid4().hex[:16]
    sess = DocumentSession(
        doc_id=doc_id,
        filename=file.filename or "document.pdf",
        pdf_bytes=raw,
        page_count=page_count,
        pages=pages,
    )
    with _SESSIONS_LOCK:
        _purge_expired_sessions()
        _SESSIONS[doc_id] = sess

    return {
        "doc_id": doc_id,
        "filename": sess.filename,
        "page_count": page_count,
        "pages": pages,
    }


@app.get("/api/doc/{doc_id}/page/{page_idx}/image")
def get_page_image(
    doc_id: str,
    page_idx: int,
    dpi: int = Query(default=150, ge=72, le=300),
) -> Response:
    sess = _get_session(doc_id)
    try:
        png_bytes, _, _ = render_page_png(sess.pdf_bytes, page_idx=page_idx, dpi=dpi)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/doc/{doc_id}/detect")
def run_detection(doc_id: str, req: DetectRequest) -> dict[str, Any]:
    sess = _get_session(doc_id)
    ai_cfg = load_homelab_ai_config(host_override=req.llama_host) if req.ai_instruction else None

    t0 = time.perf_counter()
    report = detect_redactions(
        pdf_bytes=sess.pdf_bytes,
        exact_terms=req.exact_terms,
        regex_patterns=req.regex_patterns,
        preset_ids=req.preset_ids,
        ai_instruction=req.ai_instruction,
        case_sensitive=req.case_sensitive,
        enable_ocr=req.enable_ocr,
        ai_config=ai_cfg,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    if req.append_existing and sess.boxes:
        manual_boxes = [b for b in sess.boxes if b.source == "manual"]
        combined = manual_boxes + report.boxes
    else:
        combined = report.boxes

    sess.boxes = combined
    sess.pages = [asdict(p) for p in report.pages]

    return {
        "elapsed_ms": elapsed_ms,
        "pages": sess.pages,
        "boxes": [b.to_dict() for b in sess.boxes],
        "warnings": report.warnings,
    }


@app.post("/api/doc/{doc_id}/redact")
def redact_and_download(doc_id: str, req: ApplyRequest) -> Response:
    sess = _get_session(doc_id)
    boxes = [
        RedactionBox(
            id=b.id,
            page=b.page,
            x0=min(b.x0, b.x1),
            y0=min(b.y0, b.y1),
            x1=max(b.x0, b.x1),
            y1=max(b.y0, b.y1),
            text=b.text,
            category=b.category,
            source=b.source,
            enabled=b.enabled,
        )
        for b in req.boxes
    ]

    result = apply_true_redactions(
        pdf_bytes=sess.pdf_bytes,
        boxes=boxes,
        fill_rgb=_hex_to_rgb_float(req.fill_color),
        scrub_metadata=req.scrub_metadata,
        verify=True,
    )

    stem = Path(sess.filename).stem
    out_name = f"{stem}.redacted.pdf"
    encoded_name = quote(out_name)

    return Response(
        content=result.pdf_bytes,
        media_type="application/pdf",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}",
            "X-Redactions-Applied": str(result.applied_count),
            "X-Verified-Clean": "true" if result.verified_clean else "false",
        },
    )


@app.delete("/api/doc/{doc_id}")
def clear_session(doc_id: str) -> dict[str, bool]:
    with _SESSIONS_LOCK:
        removed = _SESSIONS.pop(doc_id, None) is not None
    return {"removed": removed}
