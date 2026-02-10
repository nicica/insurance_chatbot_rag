
from dataclasses import dataclass
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pypdf import PdfReader


SECTION_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)*\.)\s+(?P<title>.+?)\s*$")

ALLCAPS_MIN_LEN = 8  
ALLCAPS_RATIO = 0.7  

def normalize_pdf_text_keep_lines(text: str) -> str:
    """
    Normalize extracted PDF text while preserving line breaks for heading detection.

    - Unicode normalize (NFKC)
    - Remove soft hyphens
    - Fix hyphenation across line breaks
    - Normalize CRLF -> LF
    - Strip and de-duplicate whitespace per line
    - Drop empty lines
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")  
    
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines: List[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)

    return "\n".join(lines)


def is_allcaps_heading(line: str) -> bool:
    """
    Heuristic: treat a short line as a heading if it is mostly uppercase letters.
    This is optional and should be used carefully.
    """
    if len(line) < ALLCAPS_MIN_LEN:
        return False

    letters = [c for c in line if c.isalpha()]
    if not letters:
        return False

    upper = sum(1 for c in letters if c.isupper())
    return (upper / len(letters)) >= ALLCAPS_RATIO


def detect_section_header(line: str) -> Optional[str]:
    """
    Returns a normalized section string if the line looks like a section header,
    otherwise returns None.
    """
    m = SECTION_RE.match(line)
    if m:
        num = m.group("num")
        title = m.group("title").strip()
        return f"{num} {title}".strip()

    if is_allcaps_heading(line):
        return line.strip()

    return None

def extract_pages(pdf_path: str | Path) -> List[Tuple[int, str]]:
    """
    Extract and normalize text for each page. Page numbers are 1-indexed.
    Returns: [(page_num, normalized_text), ...]
    """
    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))

    pages: List[Tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        norm = normalize_pdf_text_keep_lines(raw)
        pages.append((page_num, norm))
    return pages

@dataclass
class SectionBuffer:
    section: str
    pages: List[int]
    lines: List[str]

    def add_page(self, page_num: int) -> None:
        if not self.pages or self.pages[-1] != page_num:
            self.pages.append(page_num)

    def add_line(self, line: str) -> None:
        self.lines.append(line)

    def text(self) -> str:
        return " ".join(self.lines).strip()


def accumulate_sections_across_pages(
    pages: List[Tuple[int, str]],
    file_name: str,
) -> List[Dict[str, Any]]:
    """
    Stream through all pages, detect section headers, and accumulate section text across pages.
    Returns a list of section records:
      {
        "source": source,
        "file": file_name,
        "section": section_title,
        "pages": [..],
        "text": "...",
      }
    """

    sections: List[Dict[str, Any]] = []
    current: Optional[SectionBuffer] = None

    def flush() -> None:
        nonlocal current
        if current and current.text():
            sections.append(
                {
                    "source": file_name,
                    "section": current.section,
                    "pages": current.pages,
                    "text": current.text(),
                }
            )
        current = None

    for page_num, page_text in pages:
        if not page_text:
            continue

        for line in page_text.split("\n"):
            header = detect_section_header(line)
            if header:
                flush()
                current = SectionBuffer(section=header, pages=[page_num], lines=[])
                continue

            if current is not None:
                current.add_page(page_num)
                current.add_line(line)

    flush()
    return sections

def chunk_text_by_words(text: str, target_words: int = 220, overlap_words: int = 40) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    n = len(words)

    while start < n:
        end = min(start + target_words, n)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break
        start = max(0, end - overlap_words)

    return chunks


def chunk_sections(
    section_records: List[Dict[str, Any]],
    target_words: int = 220,
    overlap_words: int = 40,
) -> List[Dict[str, Any]]:
    """
    Turn each accumulated section into passages (chunks) with pages metadata.
    Each chunk inherits the section's pages list.
    """
    passages: List[Dict[str, Any]] = []

    for rec in section_records:
        chunks = chunk_text_by_words(rec["text"], target_words=target_words, overlap_words=overlap_words)
        for i, ch in enumerate(chunks, start=1):
            passages.append(
                {
                    "source": rec["source"],
                    "section": rec["section"],
                    "pages": rec["pages"],
                    "text": ch,
                }
            )

    return passages

def build_passages_from_pdf(
    pdf_path: str | Path,
    target_words: int = 220,
    overlap_words: int = 40,
) -> List[Dict[str, Any]]:
    """
    1) Extract & normalize per page (keep line breaks)
    2) Detect section headers
    3) Accumulate section text across pages
    4) Chunk within section
    5) Attach pages list to each chunk
    """
    pdf_path = Path(pdf_path)
    pages = extract_pages(pdf_path)
    section_records = accumulate_sections_across_pages(pages, file_name=pdf_path.name)
    passages = chunk_sections(section_records, target_words=target_words, overlap_words=overlap_words)
    return passages



if __name__ == "__main__":
    
    documents_raw = Path("../data/documents_raw")

    metadata_list = []
    for f in documents_raw.iterdir():
        if f.is_file() and f.suffix.lower() == ".pdf":
            file_name = documents_raw / f.name
            chunks = build_passages_from_pdf(file_name, target_words=600, overlap_words=80)
            print(f"Extracted {len(chunks)} chunks from {f.name}.")
            metadata_list.extend(chunks)


    with open("../data/processed/documents_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)
    