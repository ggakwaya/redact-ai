# Redact-AI — True Local & Homelab PDF Sanitizer

A lightweight, 100% local PDF redaction tool (Web UI + CLI) built for tax slips, financial statements, and personal documents.

Unlike PDF annotations that merely draw a black rectangle over text, **Redact-AI permanently deletes underlying character glyphs from the PDF content stream, overwrites intersecting pixels inside scanned images, scrubs metadata/XMP/thumbnails, and verifies the sanitized output stream.**

## Key Features

1. **True PDF Sanitization (`PyMuPDF`)**:
   - Removes glyphs from content streams (`PDF_REDACT_TEXT_REMOVE`) — `pdftotext` and copy-paste cannot recover redacted values.
   - Burns black pixels directly into embedded page images (`PDF_REDACT_IMAGE_PIXELS`).
   - Scrubs metadata, XMP, thumbnails, form fields, and garbage-collects unreferenced xref objects (`garbage=4`).
2. **Scanned PDF Support (`RapidOCR` ONNX)**:
   - Automatically OCRs image-only / scanned tax forms locally (~700 ms/page on Apple M2 Pro) with sub-line bounding-box interpolation. Zero external Tesseract install needed.
3. **3-Layer Detection + Manual Canvas Editor**:
   - **Exact Strings & Custom Regex**
   - **Built-in Tax/PII Presets**: US SSN & Canadian NAS/SIN (including Luhn-validated 9-digit SINs), Employer Tax IDs (EIN / CRA BN / Quebec NEQ), Bank Transit numbers, Emails, Phones, Postal/ZIP codes, Dates.
   - **Stateless Homelab AI (`llama-server` on CT 106 `:11501`)**: Natural-language extraction (*"Redact my SSN, employer name, and bank account numbers"*) using Qwen3.6-35B-A3B with grammar-enforced `json_schema`.
4. **Strict Privacy Guardrails**:
   - **Zero `MEMORY_API` writes**: Unlike interactive `ask` commands in `homelab-ai-assistant`, Redact-AI talks directly to `llama-server` (`192.168.1.205:11501`) in stateless mode so SSNs/NAS never enter `192.168.1.206:5000` or `~/.cache/homelab-ai-memory.txt`.
   - **Safe secret parsing**: Reads `LLAMA35B_API_KEY` from `~/.cache/homelab-ai-secrets.local` without shell execution (matching `_ai_secrets_parse`).
   - **RAM-only Web UI**: Uploaded PDFs stay strictly in Python process memory and can be purged on click (or auto-expire).

---

## Quick Start on macOS (Apple Silicon)

```zsh
cd /Users/gabe/dev/tools/redact-ai

# Sync isolated virtualenv with uv
uv sync --extra dev

# Check Homelab llama-server status & available presets
uv run redact-ai status

# Launch the interactive Web UI (opens on http://127.0.0.1:8420)
uv run redact-ai serve
```

### CLI Usage

```zsh
# 1. Redact all SSNs / Canadian NAS + specific exact text
uv run redact-ai run tax_2026.pdf -p ssn_nas -t "Jean Tremblay"

# 2. Dry-run preview coordinates without writing an output file
uv run redact-ai run tax_2026.pdf -p ssn_nas -p bank_transit --dry-run

# 3. Natural-language AI redaction via Homelab CT 106 (:11501) + deterministic SSN preset
uv run redact-ai run rl1_releve.pdf \
  -p ssn_nas \
  --ai "Redact employer names, full street addresses, and bank account numbers" \
  -o rl1_clean.pdf
```

---

## Homelab Deployment (Proxmox LXC + Nginx Proxy Manager)

Following your homelab architecture (`CLAUDE.md` — keep CT 115 dedicated to secrets, isolate web apps in their own unprivileged Debian LXC):

1. **Create an unprivileged Debian LXC on `pve`** (e.g. CT 118 `redact-ai`, 2 cores, 2048 MiB RAM, 8 GiB disk, `192.168.1.x/24`).
2. Copy this repository into the container and run `deploy/homelab/install-lxc.sh`:
   ```bash
   bash deploy/homelab/install-lxc.sh
   ```
3. Set `REDACT_LLAMA_API_KEY` in `/etc/redact-ai/redact-ai.env` (matching `/etc/llama/abl.key` from CT 106) and restart:
   ```bash
   systemctl restart redact-ai
   ```
4. In **CT 105 (`nginxproxymanager`)**, add a Proxy Host `redact.home.lan` → `http://192.168.1.<CT_IP>:8420` (with `client_max_body_size 50M;` in Advanced tab for large multi-page scanned PDFs).
