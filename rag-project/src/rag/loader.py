"""Load documents (.txt, .md, .pdf) from a folder."""
from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def load_documents(folder: str) -> List[Dict[str, str]]:
    """Return a list of {"source": filename, "text": content}."""
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            text = _read_pdf(path)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            docs.append({"source": path.name, "text": text})
    return docs
