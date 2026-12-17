"""STEP 1 - READ: turn any file into plain text, remembering where the text came from.

Every reader returns a ParsedFile:
  sections: pieces of text with a location ("page 3"), so answers can cite it
  tables:   spreadsheets as DataFrames, so we can also run SQL on them
  notes:    anything the user should know, for example "page 2 needed OCR"
"""
import csv
import io
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import llm

PDF_LOCK = threading.Lock()  # the PDF library can't be used by two threads at once


class UnsupportedFile(Exception):
    """We can't read this file. The message is shown to the user."""


@dataclass
class Section:
    text: str
    location: str


@dataclass
class ParsedFile:
    kind: str
    sections: list[Section] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def read_file(path: Path) -> ParsedFile:
    ext = path.suffix.lower()
    if ext in UNSUPPORTED:
        raise UnsupportedFile(UNSUPPORTED[ext])
    return READERS.get(ext, read_text)(path)  # unknown type: try it as text


# ---------- PDF ----------
def read_pdf(path: Path) -> ParsedFile:
    import pypdfium2 as pdfium

    out = ParsedFile("pdf")
    scanned = []
    empty = []
    with PDF_LOCK:
        try:
            pdf = pdfium.PdfDocument(path)
        except pdfium.PdfiumError as e:
            raise UnsupportedFile(f"This PDF can't be opened. It may be damaged or password-protected ({e}).")
        try:
            for number, page in enumerate(pdf, start=1):
                text = page.get_textpage().get_text_bounded().replace("\r\n", "\n").strip()
                if len(text) < 20:  # almost no text: probably a scan, so read the picture of the page
                    text = ocr(page.render(scale=2.5).to_pil()) or text
                    scanned.append(str(number))
                if text:
                    out.sections.append(Section(text, f"page {number}"))
                else:
                    empty.append(str(number))
        finally:
            pdf.close()
    if scanned:
        out.notes.append(f"Read with OCR because there was little or no text: page {', '.join(scanned)}")
    if empty:
        out.notes.append(f"No text found, so not searchable: page {', '.join(empty)}")
    return out


def render_pdf_page(path: Path, number: int):
    """Used by the viewer. Returns (picture of the page, number of pages)."""
    import pypdfium2 as pdfium

    with PDF_LOCK:
        pdf = pdfium.PdfDocument(path)
        try:
            return pdf[number - 1].render(scale=1.5).to_pil(), len(pdf)
        finally:
            pdf.close()


# ---------- Images ----------
@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr(image) -> str:
    """Read printed text in a picture. Runs on your computer."""
    import numpy as np

    lines, _ = _ocr_engine()(np.array(image.convert("RGB"))[:, :, ::-1])
    return "\n".join(line[1] for line in lines or [])


def read_image(path: Path) -> ParsedFile:
    from PIL import Image, ImageOps

    out = ParsedFile("image")
    try:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as e:
        raise UnsupportedFile(f"This image can't be opened ({e}).")

    # Two views of a picture: the words in it (OCR) and what it shows (vision model).
    text = ocr(image)
    if text:
        out.sections.append(Section(f"Text in the image {path.name}:\n{text}", "text in image"))
    try:
        image.thumbnail((1280, 1280))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
        description = llm.describe_image(buffer.getvalue())
        out.sections.append(Section(f"Description of the image {path.name}:\n{description}", "image description"))
    except llm.LLMError as e:
        out.notes.append(f"Only the text in this image is searchable, not what it shows. {e}")
    return out


# ---------- Spreadsheets ----------
def read_excel(path: Path) -> ParsedFile:
    out = ParsedFile("spreadsheet")
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=None)
    except Exception as e:
        raise UnsupportedFile(f"This spreadsheet can't be opened ({e}).")
    for name, raw in sheets.items():
        raw = raw.dropna(how="all").dropna(how="all", axis=1)
        if raw.empty:
            continue
        # Real sheets often have a title above the table. The header is the first well-filled row.
        filled = raw.notna().sum(axis=1)
        header = int((filled >= 0.6 * filled.max()).to_numpy().argmax())
        for row in raw.iloc[:header].itertuples(index=False):
            out.sections.append(Section(" ".join(str(v) for v in row if pd.notna(v)), f"sheet {name}"))
        table = raw.iloc[header + 1:].infer_objects()
        table.columns = [str(c) if pd.notna(c) else f"column_{i + 1}" for i, c in enumerate(raw.iloc[header])]
        out.tables[str(name)] = table.reset_index(drop=True)
    return out


def read_csv(path: Path) -> ParsedFile:
    text = decode(path)
    if not text.strip():
        raise UnsupportedFile("This file is empty.")
    if path.suffix.lower() == ".tsv":
        separator = "\t"
    else:
        try:
            separator = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
        except csv.Error:
            separator = ","
    try:
        # Read everything as text first. Otherwise an ID like 00712 would silently become 712.
        table = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, skipinitialspace=True)
    except Exception as e:
        raise UnsupportedFile(f"This CSV can't be read as a table ({e}).")
    for column in table.columns:
        table[column] = to_numbers(table[column])
    return ParsedFile("spreadsheet", tables={path.stem: table})


NUMBER = re.compile(r"-?(0|[1-9]\d*|[1-9]\d{0,2}(,\d{2,3})+)(\.\d+)?")  # also 1,00,000 and 100,000


def to_numbers(column: pd.Series) -> pd.Series:
    values = column.dropna().str.strip()
    if len(values) and values.map(lambda v: bool(NUMBER.fullmatch(v)) and len(v) <= 15).all():
        return pd.to_numeric(column.str.strip().str.replace(",", ""))
    return column


# ---------- Word, PowerPoint, web pages ----------
def read_docx(path: Path) -> ParsedFile:
    import docx
    from docx.table import Table

    try:
        document = docx.Document(str(path))
    except Exception as e:
        raise UnsupportedFile(f"This Word file can't be opened ({e}).")
    out, heading, lines = ParsedFile("word"), "start", []

    def close_section():
        if lines:
            out.sections.append(Section("\n\n".join(lines), f"section: {heading}"))

    for block in document.iter_inner_content():
        if isinstance(block, Table):
            lines.append("\n".join(" | ".join(c.text.strip() for c in row.cells) for row in block.rows))
        elif block.text.strip():
            if (block.style.name if block.style else "").startswith(("Heading", "Title")):
                close_section()
                heading, lines = block.text.strip(), []
            lines.append(block.text.strip())
    close_section()
    return out


def read_pptx(path: Path) -> ParsedFile:
    from pptx import Presentation

    try:
        deck = Presentation(str(path))
    except Exception as e:
        raise UnsupportedFile(f"This PowerPoint file can't be opened ({e}).")
    out = ParsedFile("slides")
    for number, slide in enumerate(deck.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False) and shape.has_table:
                parts += [" | ".join(c.text for c in row.cells) for row in shape.table.rows]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            parts.append(slide.notes_slide.notes_text_frame.text)
        text = "\n".join(p.strip() for p in parts if p.strip())
        if text:
            out.sections.append(Section(text, f"slide {number}"))
    return out


def read_html(path: Path) -> ParsedFile:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(decode(path), "html.parser")
    for tag in soup(["script", "style", "nav", "noscript"]):
        tag.decompose()
    return ParsedFile("web page", [Section(soup.get_text("\n", strip=True), "page")])


# ---------- Plain text, code, JSON and anything else that is really text ----------
def decode(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data[:8000]:
        raise UnsupportedFile(f"I don't know how to read {path.suffix or 'this type of'} files yet.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def read_text(path: Path) -> ParsedFile:
    return ParsedFile("text", [Section(decode(path), "text")])


READERS = {
    ".pdf": read_pdf,
    **dict.fromkeys([".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"], read_image),
    **dict.fromkeys([".xlsx", ".xlsm", ".xls"], read_excel),
    **dict.fromkeys([".csv", ".tsv"], read_csv),
    ".docx": read_docx,
    ".pptx": read_pptx,
    **dict.fromkeys([".html", ".htm"], read_html),
}

UNSUPPORTED = {
    ".doc": "This is the old Word format. Save it as .docx and upload it again.",
    ".ppt": "This is the old PowerPoint format. Save it as .pptx and upload it again.",
    **dict.fromkeys([".zip", ".rar", ".7z", ".gz"], "Unpack this archive and upload the files inside it."),
    **dict.fromkeys([".mp3", ".wav", ".m4a", ".mp4", ".mov", ".mkv"],
                    "Audio and video need a transcript first. See the ideas in the README."),
}
