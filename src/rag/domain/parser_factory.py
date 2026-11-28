from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from pypdf import PdfReader

class BaseParser(ABC):
    """Abstract base parser for extracting and cleaning file content."""

    @abstractmethod
    def parse(self, content: bytes, file_name: str = "") -> tuple[str, dict[str, Any]]:
        """Extract raw text and parser-specific metadata from raw bytes."""
        pass

    def clean(self, text: str) -> str:
        """Normalize whitespace and strip control characters."""
        if not text:
            return ""
        cleaned = re.sub(r"\r\n|\r", "\n", text)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()


class TextParser(BaseParser):
    """Parser for plain text, markdown, JSON, CSV, and code files."""

    def parse(self, content: bytes, file_name: str = "") -> tuple[str, dict[str, Any]]:
        text = content.decode("utf-8", errors="replace")
        ext = Path(file_name).suffix.lower()

        if ext == ".json":
            try:
                parsed = json.loads(text)
                text = json.dumps(parsed, indent=2)
            except Exception:
                pass
        elif ext == ".csv":
            reader = csv.reader(io.StringIO(text))
            rows = [", ".join(row) for row in reader]
            text = "\n".join(rows)

        return text, {"parser": "TextParser", "char_count": len(text)}


class PDFParser(BaseParser):
    """Parser for PDF documents (uses pypdf if installed, with safe fallback)."""

    def parse(self, content: bytes, file_name: str = "") -> tuple[str, dict[str, Any]]:
        try:
           

            reader = PdfReader(io.BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages)
            return text, {"parser": "PDFParser", "page_count": len(reader.pages)}
        except ImportError:
            # Lightweight fallback so demos work even before pypdf is installed
            raw_text = content.decode("latin-1", errors="ignore")
            extracted = " ".join(re.findall(r"\(([^\(\)]{3,})\)", raw_text))
            return (
                extracted or f"[PDF binary content: {file_name} ({len(content)} bytes)]",
                {"parser": "PDFParserFallback", "byte_size": len(content)},
            )


class WordParser(BaseParser):
    """Parser for .docx files (uses python-docx if installed, or built-in XML unzip)."""

    def parse(self, content: bytes, file_name: str = "") -> tuple[str, dict[str, Any]]:
        try:
            import docx  # type: ignore

            doc = docx.Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs), {
                "parser": "WordParser",
                "paragraph_count": len(paragraphs),
            }
        except ImportError:
            # Standard .docx is a zip archive containing word/document.xml
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    xml_bytes = zf.read("word/document.xml")
                root = ET.fromstring(xml_bytes)
                texts = [node.text for node in root.iter() if node.tag.endswith("}t") and node.text]
                return " ".join(texts), {"parser": "WordXmlParser"}
            except Exception:
                return f"[Word document: {file_name}]", {"parser": "WordParserFallback"}


class ExcelParser(BaseParser):
    """Parser for .xlsx/.xls spreadsheets (uses openpyxl if installed, or XML fallback)."""

    def parse(self, content: bytes, file_name: str = "") -> tuple[str, dict[str, Any]]:
        try:
            import openpyxl  # type: ignore

            wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
            sheets_text: list[str] = []
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                rows: list[str] = []
                for row in sheet.iter_rows(values_only=True):
                    row_vals = [str(cell) for cell in row if cell is not None]
                    if row_vals:
                        rows.append(" | ".join(row_vals))
                if rows:
                    sheets_text.append(f"--- Sheet: {sheet_name} ---\n" + "\n".join(rows))
            return "\n\n".join(sheets_text), {
                "parser": "ExcelParser",
                "sheet_count": len(wb.sheetnames),
            }
        except ImportError:
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    if "xl/sharedStrings.xml" in zf.namelist():
                        xml_bytes = zf.read("xl/sharedStrings.xml")
                        root = ET.fromstring(xml_bytes)
                        strings = [
                            node.text for node in root.iter() if node.tag.endswith("}t") and node.text
                        ]
                        return "\n".join(strings), {"parser": "ExcelXmlParser"}
            except Exception:
                pass
            return f"[Excel spreadsheet: {file_name}]", {"parser": "ExcelParserFallback"}


class ParserFactory:
    """Factory Pattern: returns the appropriate parser based on file extension."""

    _parsers: dict[str, BaseParser] = {
        "pdf": PDFParser(),
        "docx": WordParser(),
        "doc": WordParser(),
        "xlsx": ExcelParser(),
        "xls": ExcelParser(),
        "txt": TextParser(),
        "md": TextParser(),
        "csv": TextParser(),
        "json": TextParser(),
        "py": TextParser(),
    }
    _default_parser: BaseParser = TextParser()

    @classmethod
    def get_parser(cls, file_name_or_ext: str) -> BaseParser:
        ext = file_name_or_ext.lower().lstrip(".")
        if "." in ext:
            ext = ext.rsplit(".", 1)[-1]
        return cls._parsers.get(ext, cls._default_parser)

    @classmethod
    def register_parser(cls, extension: str, parser: BaseParser) -> None:
        cls._parsers[extension.lower().lstrip(".")] = parser
