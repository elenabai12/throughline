"""Opt-in local extraction evidence; no clients, credentials, or shared logging."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from pydantic import ValidationError


DIAGNOSTICS_DIR = Path(__file__).resolve().parent / ".throughline_diagnostics"


def _save(record):
    """Best effort: never interrupt tutoring or print extraction content."""
    try:
        DIAGNOSTICS_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Unique names prevent overwrites; NamedTemporaryFile creates mode 0600.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="extraction-", suffix=".json",
            dir=DIAGNOSTICS_DIR, delete=False,
        ) as output:
            json.dump(record, output, ensure_ascii=True, indent=2)
            output.write("\n")
    except Exception:
        # Diagnostics must not change results, fallback behavior, or exceptions.
        pass


def parse_with_diagnostics(raw_content, parser, renderer):
    """Preserve raw/parsed/Markdown stages when explicitly enabled with '1'.

    Only response content and selected canonical fields are recorded, never the
    provider response object, request, headers, environment, or exception text.
    The same pure sidebar renderer supplies the formula Markdown for inspection.
    JSON encoding plus repr fields make backslashes and control characters visible.
    """
    if os.getenv("THROUGHLINE_EXTRACTION_DIAGNOSTICS") != "1":
        return parser(raw_content)

    record = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_response": raw_content,
        "raw_response_repr": repr(raw_content),
    }
    try:
        parsed = parser(raw_content)
    except Exception as error:
        record["stage"] = "parse_failed"
        record["error_type"] = type(error).__name__
        if isinstance(error, json.JSONDecodeError):
            record["json_error_location"] = {
                "line": error.lineno, "column": error.colno, "position": error.pos,
            }
        elif isinstance(error, ValidationError):
            record["validation_errors"] = error.errors(
                include_input=False, include_context=False, include_url=False
            )
        _save(record)
        raise

    try:
        record["parsed_notations"] = parsed["notations"]
        record["parsed_latex"] = [
            {"id": formula["id"], "latex": formula["latex"],
             "latex_repr": repr(formula["latex"])}
            for formula in parsed["formulas"]
        ]
        markdown = renderer(parsed)[2]
        record["formula_markdown"] = markdown
        record["formula_markdown_repr"] = repr(markdown)
        record["stage"] = "rendered"
    except Exception as error:
        record["stage"] = "diagnostic_render_failed"
        record["error_type"] = type(error).__name__
    _save(record)
    return parsed
