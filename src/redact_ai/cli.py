"""CLI interface for Redact-AI: `redact-ai serve`, `redact-ai run`, `redact-ai status`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .ai_detector import check_ai_status
from .config import load_homelab_ai_config
from .patterns import PRESETS
from .redactor import apply_true_redactions, detect_redactions


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_homelab_ai_config(host_override=args.llama_host)
    st = check_ai_status(cfg)
    print(f"Homelab llama-server ({st.host}): {'ONLINE' if st.reachable else 'OFFLINE'}")
    if st.reachable:
        print(f"  Model : {st.model or 'local'}")
        print("  Mode  : Stateless /v1/chat/completions + strict JSON schema (MEMORY_API untouched)")
    elif st.error:
        print(f"  Reason: {st.error}")
    print("\nAvailable deterministic presets:")
    for p in PRESETS.values():
        print(f"  --preset {p.id:<18} {p.label}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Starting Redact-AI Web UI at http://{args.host}:{args.port}")
    print("Privacy: All uploaded PDFs stay in RAM only (no temp files, no MEMORY_API logging).")
    uvicorn.run(
        "redact_ai.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: Input PDF not found: {in_path}", file=sys.stderr)
        return 1

    out_path = (
        Path(args.output)
        if args.output
        else in_path.with_name(f"{in_path.stem}.redacted.pdf")
    )

    if not (args.text or args.regex or args.preset or args.ai):
        print(
            "Error: Specify at least one rule (--text, --regex, --preset, or --ai).",
            file=sys.stderr,
        )
        return 1

    pdf_bytes = in_path.read_bytes()
    ai_cfg = load_homelab_ai_config(host_override=args.llama_host) if args.ai else None

    t0 = time.perf_counter()
    report = detect_redactions(
        pdf_bytes=pdf_bytes,
        exact_terms=args.text,
        regex_patterns=args.regex,
        preset_ids=args.preset,
        ai_instruction=args.ai,
        case_sensitive=args.case_sensitive,
        enable_ocr=not args.no_ocr,
        ai_config=ai_cfg,
    )
    detect_ms = (time.perf_counter() - t0) * 1000

    for w in report.warnings:
        print(f"Warning: {w}", file=sys.stderr)

    ocr_pages = [p.page + 1 for p in report.pages if p.used_ocr]
    if ocr_pages:
        print(f"RapidOCR scanned pages analyzed: {ocr_pages}")

    print(f"Detected {len(report.boxes)} redaction box(es) across {len(report.pages)} page(s) in {detect_ms:.1f} ms:")
    for idx, b in enumerate(report.boxes, 1):
        print(
            f"  [{idx:02d}] p.{b.page + 1} ({b.x0:.1f},{b.y0:.1f}..{b.x1:.1f},{b.y1:.1f}) "
            f"[{b.category} | {b.source}] -> {b.text!r}"
        )

    if args.dry_run:
        print("Dry-run complete (no file written).")
        return 0

    if not report.boxes:
        print("No matches found; skipping output generation.", file=sys.stderr)
        return 2

    t1 = time.perf_counter()
    res = apply_true_redactions(
        pdf_bytes=pdf_bytes,
        boxes=report.boxes,
        scrub_metadata=not args.keep_metadata,
        verify=True,
    )
    redact_ms = (time.perf_counter() - t1) * 1000

    out_path.write_bytes(res.pdf_bytes)
    print(
        f"Saved sanitized PDF -> {out_path} ({res.applied_count} boxes removed on "
        f"{res.pages_touched} page(s) in {redact_ms:.1f} ms)"
    )
    if res.unverified_pages:
        pages = ", ".join(str(p + 1) for p in res.unverified_pages)
        print(f"Note: OCR/manual boxes on page(s) {pages} cannot be text-verified; check them visually.")
    if res.verified_clean:
        print("Verification: CLEAN (0 redacted text strings remain in output stream).")
    else:
        print("Verification warning:", file=sys.stderr)
        for leak in res.remaining_leaks:
            print(f"  - {leak}", file=sys.stderr)
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="redact-ai",
        description="Local & Homelab True PDF Redactor (PyMuPDF + RapidOCR + stateless CT 106 llama-server).",
    )
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Launch the interactive local Web UI")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1, use 0.0.0.0 for LAN/LXC)")
    p_serve.add_argument("--port", type=int, default=8420, help="Bind port (default: 8420)")
    p_serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    p_serve.set_defaults(func=_cmd_serve)

    # status
    p_status = sub.add_parser("status", help="Check Homelab llama-server connectivity and list presets")
    p_status.add_argument("--llama-host", default=None, help="Override LLAMA_35B_HOST (e.g. 192.168.1.205:11501)")
    p_status.set_defaults(func=_cmd_status)

    # run
    p_run = sub.add_parser("run", help="Redact a PDF file from the command line")
    p_run.add_argument("input", help="Path to input PDF")
    p_run.add_argument("-o", "--output", default=None, help="Output PDF path (default: <input>.redacted.pdf)")
    p_run.add_argument(
        "-t", "--text", action="append", default=[], help="Exact string to redact (repeatable)"
    )
    p_run.add_argument(
        "-r", "--regex", action="append", default=[], help="Custom regular expression to redact (repeatable)"
    )
    p_run.add_argument(
        "-p",
        "--preset",
        action="append",
        choices=list(PRESETS.keys()),
        default=[],
        help="Built-in PII preset (repeatable, e.g. --preset ssn_nas)",
    )
    p_run.add_argument(
        "--ai",
        default=None,
        help="Natural-language redaction prompt via stateless Homelab llama-server (e.g. 'Redact SSN, employer name, and account numbers')",
    )
    p_run.add_argument("--case-sensitive", action="store_true", help="Match exact/regex terms case-sensitively")
    p_run.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR fallback for scanned PDFs")
    p_run.add_argument("--keep-metadata", action="store_true", help="Skip PDF metadata/XMP/thumbnail scrubbing")
    p_run.add_argument("--dry-run", action="store_true", help="List detected redaction coordinates without writing PDF")
    p_run.add_argument("--llama-host", default=None, help="Override LLAMA_35B_HOST")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # Default convenience: `redact-ai` with no args starts the local Web UI
        return _cmd_serve(argparse.Namespace(host="127.0.0.1", port=8420, reload=False))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
