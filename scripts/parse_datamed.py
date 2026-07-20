#!/usr/bin/env python3
"""Parse every non-mp4 data type in DataMed/ into JSONL.

Emits, per source file, two JSONL files under DataMed/jsonl/<category>/:
  * <slug>.records.jsonl  -- canonical structured records (one object per row/
                             question/passage), with typed fields + provenance.
  * <slug>.chat.jsonl     -- OpenAI chat-format examples derived from the records
                             (matches the {"messages":[...]} format that
                             build_jsonl.py already produces for transcripts).

Plus two combined files aggregating everything:
  DataMed/jsonl/combined.records.jsonl
  DataMed/jsonl/combined.chat.jsonl

Sources handled:
  xlsx  -> disease/drug tables            (one record per table row)
  docx  -> module exam Q/A + resource doc (one record per question; extract-as-is,
                                           no fabricated correct answer)
  pdf   -> NBME practice exams            (one record per item; real Correct Answer
                                           captured when present in the source)
           CP_Heme chart / Netter atlas   (one passage record per page)
  transcripts json -> already-transcribed video narration (one record per video)

The Neuroradiology .zip is skipped -- it contains only Flash (.swf) animations
with no parseable text.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import openpyxl
import docx
import fitz  # PyMuPDF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "DataMed"
OUT_DIR = DATA_DIR / "jsonl"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def slugify(name: str) -> str:
    s = re.sub(r"[^\w\s-]", "", Path(name).stem).strip().lower()
    s = re.sub(r"[\s_]+", "-", s)
    return re.sub(r"-+", "-", s).strip("-") or "file"


def norm(text) -> str:
    if text is None:
        return ""
    return re.sub(r"[ \t]+", " ", str(text)).replace("\r", "").strip()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def chat(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ]
    }


SYS_TABLE = (
    "You are a medical knowledge assistant. Provide accurate information about "
    "diseases, disorders, and drugs."
)
SYS_EXAM = (
    "You are a medical board-exam tutor. Present practice questions and their "
    "answer choices faithfully."
)
SYS_NBME = (
    "You are a USMLE Step 1 tutor. Answer NBME-style clinical vignette questions "
    "and explain the reasoning."
)
SYS_REF = "You are a medical reference assistant."


# ---------------------------------------------------------------------------
# xlsx: disease / drug tables
# ---------------------------------------------------------------------------

HEADER_KEYS = {
    "drug", "drugs", "disease", "disorder", "disease/disorder", "use", "uses",
    "moa", "mechanism", "mechanism of action", "side effects", "side effect",
    "notes", "characteristics", "name", "symptoms", "presentation", "signs",
    "treatment", "diagnosis", "labs", "buzzwords", "pearls", "pathophysiology",
    "clinical features", "findings",
}
NAME_LABELS = {"drug", "drugs", "disease", "disorder", "disease/disorder", "name"}


def _is_header_row(cells: list[str]) -> bool:
    labels = [c.lower() for c in cells if c]
    hits = sum(1 for lbl in labels if lbl in HEADER_KEYS)
    return hits >= 2


def parse_xlsx(path: Path) -> list[dict]:
    records: list[dict] = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        header: dict[int, str] = {}
        name_col: int | None = None
        cat_cols: list[int] = []          # blank-labeled columns => grouping/category
        section = ""
        for raw in ws.iter_rows(values_only=True):
            cells = [norm(c) for c in raw]
            if not any(cells):
                continue
            nonempty = [c for c in cells if c]

            if _is_header_row(cells):
                header = {i: c for i, c in enumerate(cells) if c and c.strip()}
                name_col = next(
                    (i for i, c in header.items() if c.lower() in NAME_LABELS), None
                )
                if name_col is None and header:
                    name_col = min(header)
                # columns present in the row but not captured as labels (blank
                # header cells) act as a grouping/category column.
                cat_cols = [
                    i for i in range(len(cells))
                    if i not in header and i < (name_col or 0)
                ]
                section = ""
                continue

            # single populated cell (and not under an active header's name col) =>
            # a section / category banner
            if len(nonempty) == 1 and (not header or cells[name_col] == "" if name_col is not None else True):
                section = nonempty[0]
                continue

            if not header or name_col is None:
                continue

            name = cells[name_col] if name_col < len(cells) else ""
            fields = {
                header[i]: cells[i]
                for i in header
                if i != name_col and i < len(cells) and cells[i]
            }
            category = next(
                (cells[i] for i in cat_cols if i < len(cells) and cells[i]), section
            )
            if not name and not fields:
                continue
            if not name:
                # orphan attribute row with no entity name -- skip
                continue
            records.append({
                "type": "table_entry",
                "source": path.name,
                "sheet": ws.title,
                "category": category or None,
                "name": name,
                "fields": fields,
            })
    wb.close()
    return records


def chat_from_table(rec: dict) -> dict | None:
    if not rec["fields"]:
        return None
    ctx = f" (in {rec['category']})" if rec.get("category") else ""
    user = f"Describe {rec['name']}{ctx}."
    body = "\n".join(f"{k}: {v}" for k, v in rec["fields"].items())
    assistant = f"{rec['name']}\n{body}"
    return chat(SYS_TABLE, user, assistant)


# ---------------------------------------------------------------------------
# docx: module exam Q/A  &  resource "bible"
# ---------------------------------------------------------------------------

NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _ilvl(p) -> int | None:
    numpr = p._p.find(".//" + NS + "numPr")
    if numpr is None:
        return None
    il = numpr.find(NS + "ilvl")
    return int(il.get(NS + "val")) if il is not None and il.get(NS + "val") else 0


def _module_from_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"\b(module|exam|practice|questions?|answers?|final)\b", "", stem,
                  flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", stem).strip() or Path(name).stem


def parse_exam_docx(path: Path) -> list[dict]:
    is_answers = re.search(r"answer", path.name, re.IGNORECASE) is not None
    module = _module_from_name(path.name)
    doc = docx.Document(path)

    records: list[dict] = []
    section = ""
    cur: dict | None = None
    idx = 0

    def flush():
        nonlocal cur
        if cur and cur["question"] and cur["choices"]:
            records.append(cur)
        cur = None

    for p in doc.paragraphs:
        text = norm(p.text)
        if not text:
            continue
        lvl = _ilvl(p)
        if lvl == 0:
            flush()
            idx += 1
            cur = {
                "type": "exam_question",
                "source": path.name,
                "module": module,
                "section": section or None,
                "index": idx,
                "source_kind": "answers" if is_answers else "questions",
                "question": text,
                "choices": [],
            }
        elif lvl is not None and lvl >= 1:
            if cur is not None:
                cur["choices"].append(text)
        else:
            # un-numbered paragraph: section banner, or a continuation of the stem
            if re.match(r"^week\s*\d+", text, re.IGNORECASE) or (
                len(text) < 80 and cur is None
            ):
                section = text
                if cur is None:
                    continue
            if cur is not None and not cur["choices"]:
                cur["question"] += " " + text
            else:
                section = text
    flush()
    return records


def chat_from_exam(rec: dict) -> dict | None:
    letters = [chr(ord("A") + i) for i in range(len(rec["choices"]))]
    if rec["source_kind"] == "answers":
        body = "\n".join(rec["choices"])
        assistant = (
            "Answer choices and per-option notes (the source does not mark a "
            "single correct choice):\n" + body
        )
    else:
        opts = "\n".join(f"{l}) {c}" for l, c in zip(letters, rec["choices"]))
        assistant = "Answer choices:\n" + opts
    user = rec["question"]
    return chat(SYS_EXAM, user, assistant)


def parse_resource_docx(path: Path) -> list[dict]:
    doc = docx.Document(path)
    records: list[dict] = []
    pending_name = None
    for p in doc.paragraphs:
        text = norm(p.text)
        if not text:
            continue
        if re.match(r"^https?://", text):
            records.append({
                "type": "resource",
                "source": path.name,
                "name": pending_name or text,
                "url": text,
            })
            pending_name = None
        else:
            pending_name = text
    return records


def chat_from_resource(rec: dict) -> dict:
    user = f"What is a useful medical-school study resource related to {rec['name']}?"
    assistant = f"{rec['name']}: {rec['url']}"
    return chat(SYS_REF, user, assistant)


# ---------------------------------------------------------------------------
# pdf: NBME exams  &  reference documents
# ---------------------------------------------------------------------------

ITEM_RE = re.compile(r"Item\s+(\d+)\s+of\s+(\d+)", re.I)
SECTION_RE = re.compile(r"Exam Section\s*(\d+)", re.I)
# OCR mangles the paren/period after the option letter into }, ], etc.
OPT_RE = re.compile(r"(?m)^\s*([A-J])\s*[\)\.\}\]\},]\s*(.+)$")
CORRECT_RE = re.compile(r"Correct Answer:\s*([A-J])", re.I)
NBME_NUM_RE = re.compile(r"NBME\s*(\d+)", re.I)

# page furniture / boilerplate to strip from extracted PDF text
JUNK_LINE = re.compile(
    r"medicalstudyzone|national board of medical examiners|"
    r"comprehensive basic science self-assessment|"
    r"^\s*(calculator|lab values|help|pause|suspend|feedback|notes|previous|"
    r"next|end block|exhibit|reverse color)\s*$|"
    r"^\s*exam section\s*\d+:\s*item\s+\d+\s+of\s+\d+\s*$",
    re.I,
)


def clean_lines(text: str) -> str:
    """Drop watermark / exam-UI / boilerplate lines from extracted PDF text."""
    keep = [ln for ln in text.splitlines() if ln.strip() and not JUNK_LINE.search(ln)]
    return "\n".join(keep).strip()


def pdf_real_text_ratio(doc) -> float:
    """Fraction of pages that carry real (non-watermark) text."""
    real = sum(1 for pg in doc if len(clean_lines(pg.get_text())) > 60)
    return real / max(doc.page_count, 1)


def parse_nbme_pdf(path: Path) -> list[dict]:
    nbme = (NBME_NUM_RE.search(path.name) or [None, "?"])[1]
    doc = fitz.open(path)
    full = "\n".join(page.get_text() for page in doc)
    doc.close()

    # split on the "Item N of M" markers; track the enclosing "Exam Section K"
    # separately by position so the section prefix does not fragment the split.
    sections = [(m.start(), int(m.group(1))) for m in SECTION_RE.finditer(full)]
    markers = list(ITEM_RE.finditer(full))
    records: list[dict] = []
    for i, m in enumerate(markers):
        start = m.start()
        end = markers[i + 1].start() if i + 1 < len(markers) else len(full)
        block = full[start:end]

        section = None
        for pos, num in sections:
            if pos <= start:
                section = num
            else:
                break

        body = clean_lines(block[m.end() - start:])
        opts = {ltr: norm(txt) for ltr, txt in OPT_RE.findall(body)}
        cm = CORRECT_RE.search(body)
        correct = cm.group(1).upper() if cm else None

        first_opt = OPT_RE.search(body)
        stem = norm(body[: first_opt.start()]) if first_opt else norm(body)
        stem = re.sub(r"^\s*\d+\s*[\.\)]\s*", "", stem)  # drop leading item number

        explanation = None
        if cm:
            explanation = norm(clean_lines(body[cm.end():]))
            explanation = re.sub(r"^[\s.\)]+", "", explanation)[:4000] or None

        if not stem or len(opts) < 2:
            continue
        records.append({
            "type": "nbme_item",
            "source": path.name,
            "nbme": nbme,
            "section": section,
            "item": int(m.group(1)),
            "question": stem,
            "options": opts,
            "correct_answer": correct,
            "explanation": explanation,
        })

    # figure/continuation pages can re-trigger an item's marker; keep the richest
    # block per (section, item): prefer one with an answer, then the longest.
    best: dict[tuple, dict] = {}
    for r in records:
        k = (r["section"], r["item"])
        cur = best.get(k)
        score = (r["correct_answer"] is not None, len(r["question"]) + len(r["explanation"] or ""))
        if cur is None or score > cur[0]:
            best[k] = (score, r)
    return [v[1] for v in sorted(best.values(), key=lambda x: (x[1]["section"] or 0, x[1]["item"] or 0))]


def chat_from_nbme(rec: dict) -> dict:
    opts = "\n".join(f"{k}) {v}" for k, v in sorted(rec["options"].items()))
    user = f"{rec['question']}\n{opts}"
    if rec["correct_answer"]:
        ans = f"Correct answer: {rec['correct_answer']}"
        if rec.get("explanation"):
            ans += f"\n\n{rec['explanation']}"
    else:
        ans = (
            "Answer choices are shown above; the source question file does not "
            "include the answer key."
        )
    return chat(SYS_NBME, user, ans)


def parse_reference_pdf(path: Path, label: str) -> list[dict]:
    doc = fitz.open(path)
    records: list[dict] = []
    for i, page in enumerate(doc, start=1):
        text = norm(clean_lines(page.get_text()).replace("\n", " "))
        if len(text) < 40:
            continue
        records.append({
            "type": "passage",
            "source": path.name,
            "label": label,
            "page": i,
            "text": text,
        })
    doc.close()
    return records


def chat_from_passage(rec: dict) -> dict:
    user = f"What does {rec['label']} say on page {rec['page']}?"
    return chat(SYS_REF, user, rec["text"])


# ---------------------------------------------------------------------------
# transcripts (already-transcribed video narration)
# ---------------------------------------------------------------------------

def parse_transcripts(tdir: Path) -> list[dict]:
    records: list[dict] = []
    for jp in sorted(tdir.glob("*.json")):
        if jp.name == "manifest.json":
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        text = norm((data.get("text") or "").replace("\n", " "))
        if not text:
            continue
        records.append({
            "type": "transcript",
            "source": Path(data.get("source_video", jp.stem)).name,
            "title": jp.stem,
            "text": (data.get("text") or "").strip(),
        })
    return records


def chat_from_transcript(rec: dict) -> dict:
    title = re.sub(r"\s*\batf\b\s*$", "", rec["title"], flags=re.IGNORECASE)
    title = re.sub(r"^\s*\d+\s*[-.]?\s*", "", title).strip()
    system = (
        "You are a clinical skills instructor. Provide accurate, detailed narration "
        "for Bates-style physical examination training videos."
    )
    user = f"Provide the full narration for the physical exam training video on: {title}."
    return chat(system, user, rec["text"])


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def emit(category: str, src_name: str, records: list[dict], chat_fn) -> tuple[int, int]:
    """Write per-source records + chat jsonl; return (n_records, n_chat)."""
    slug = slugify(src_name)
    rec_path = OUT_DIR / category / f"{slug}.records.jsonl"
    chat_rows = [c for c in (chat_fn(r) for r in records) if c]
    write_jsonl(rec_path, records)
    write_jsonl(OUT_DIR / category / f"{slug}.chat.jsonl", chat_rows)
    return len(records), len(chat_rows)


def main() -> int:
    all_records: list[dict] = []
    all_chat: list[dict] = []
    summary: list[tuple[str, int, int]] = []
    skipped: list[str] = []

    def run(category, src_name, records, chat_fn):
        chat_rows = [c for c in (chat_fn(r) for r in records) if c]
        write_jsonl(OUT_DIR / category / f"{slugify(src_name)}.records.jsonl", records)
        write_jsonl(OUT_DIR / category / f"{slugify(src_name)}.chat.jsonl", chat_rows)
        all_records.extend(records)
        all_chat.extend(chat_rows)
        summary.append((f"{category}/{src_name}", len(records), len(chat_rows)))

    # -- xlsx tables --
    for xlsx in sorted(DATA_DIR.glob("*.xlsx")):
        try:
            recs = parse_xlsx(xlsx)
            run("tables", xlsx.name, recs, chat_from_table)
        except Exception as exc:  # noqa: BLE001
            print(f"! xlsx {xlsx.name}: {exc}", file=sys.stderr)

    # -- docx: exams + resource bible --
    for docx_path in sorted(DATA_DIR.rglob("*.docx")):
        name = docx_path.name
        try:
            if re.search(r"question|answer", name, re.IGNORECASE):
                run("exams_docx", name, parse_exam_docx(docx_path), chat_from_exam)
            else:
                run("references", name, parse_resource_docx(docx_path), chat_from_resource)
        except Exception as exc:  # noqa: BLE001
            print(f"! docx {name}: {exc}", file=sys.stderr)

    # -- pdf: NBME exams + reference docs --
    for pdf in sorted(DATA_DIR.rglob("*.pdf")):
        name = pdf.name
        is_nbme = "Mock Walking Exam" in str(pdf) or NBME_NUM_RE.search(name)
        try:
            if is_nbme:
                recs = parse_nbme_pdf(pdf)
                if recs:
                    run("exams_nbme", name, recs, chat_from_nbme)
                else:
                    skipped.append(f"{name}  (NBME exam, scanned images / no text layer - needs OCR)")
                continue
            # reference PDF (Netter, Heme chart): skip if it's a scanned image with no text
            doc = fitz.open(pdf)
            ratio = pdf_real_text_ratio(doc)
            doc.close()
            if ratio < 0.15:
                skipped.append(f"{name}  (scanned images / no text layer - needs OCR)")
                continue
            label = "the Netter Atlas of Human Anatomy" if "Netter" in name else Path(name).stem
            run("references", name, parse_reference_pdf(pdf, label), chat_from_passage)
        except Exception as exc:  # noqa: BLE001
            print(f"! pdf {name}: {exc}", file=sys.stderr)

    # -- transcripts --
    tdir = DATA_DIR / "transcripts"
    if tdir.exists():
        run("transcripts", "video-transcripts", parse_transcripts(tdir),
            chat_from_transcript)

    # -- combined --
    write_jsonl(OUT_DIR / "combined.records.jsonl", all_records)
    write_jsonl(OUT_DIR / "combined.chat.jsonl", all_chat)

    print("\n=== parse_datamed summary ===")
    for name, nr, nc in summary:
        print(f"  {nr:5d} rec / {nc:5d} chat  {name}")
    print(f"  ----")
    print(f"  {len(all_records):5d} rec / {len(all_chat):5d} chat  TOTAL")
    if skipped:
        print("\n  skipped (unparseable):")
        for s in skipped:
            print(f"    - {s}")
    print(f"\nOutput: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
