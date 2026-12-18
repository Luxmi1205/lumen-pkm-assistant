"""Step 1: file -> text blocks -> overlapping chunks (with source metadata)."""
import io, re
from pathlib import Path
from pypdf import PdfReader
from docx import Document

def extract(filename, data):
    """Return a list of (page_number, section, text)."""
    ext = Path(filename).suffix.lower()
    blocks = []
    if ext == ".pdf":
        for n, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            blocks.append((n, None, page.extract_text() or ""))
    elif ext == ".docx":
        section, lines = None, []
        for p in Document(io.BytesIO(data)).paragraphs:  # note: tables are skipped
            if p.style.name.startswith("Heading"):
                blocks.append((None, section, "\n".join(lines)))
                section, lines = p.text, []
            else:
                lines.append(p.text)
        blocks.append((None, section, "\n".join(lines)))
    elif ext == ".txt":
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        # a heading is a line followed by a line of dashes
        parts = re.split(r"^(.+)\n-{3,}$", text, flags=re.M)
        blocks.append((None, None, parts[0]))
        blocks += [(None, parts[i], parts[i + 1]) for i in range(1, len(parts), 2)]
    else:
        raise ValueError("Unsupported file type. Upload PDF, DOCX or TXT.")
    blocks = [b for b in blocks if b[2].strip()]
    if not blocks:
        raise ValueError("No text found (empty file or scanned PDF).")
    return blocks

def chunk(blocks, size=180, overlap=40):
    """Sliding window over words. 180 words stays near MiniLM's input limit."""
    chunks = []
    for page, section, text in blocks:
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"page": page, "section": section,
                           "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks
