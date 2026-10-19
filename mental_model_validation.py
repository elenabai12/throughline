
import re
import unicodedata

# Maximum number of entries in each category
LIMITS = {
    "notations": 4,
    "concepts": 2,
    "formulas": 2,
}

# Required fields for each entry
REQUIRED_FIELDS = {
    "notations": ("symbol", "meaning"),
    "concepts": ("name", "connection"),
    "formulas": ("name", "latex", "interpretation"),
}

RELATION_OPERATORS = (
    "=",
    r"\le",
    r"\ge",
    r"\approx",
    r"\equiv",
    r"\iff",
    r"\Rightarrow",
    r"\propto",
)


def find_main_relation(latex: str):
    """
    Find a mathematical relationship outside
    braces, parentheses, and brackets.

    Ignore equalities inside expressions such
    as summation indices: \\sum_{i=1}^{n}.

    Returns (position, operator), or None.
    """
    depth = 0

    for i, char in enumerate(latex):
        if char in "{([":
            depth += 1

        elif char in "})]":
            depth = max(0, depth - 1)

        elif depth == 0:
            for operator in RELATION_OPERATORS:
                if latex.startswith(operator, i):
                    return i, operator

    return None


def normalize_math_symbol(symbol: str) -> str:
    """
    Normalize common LaTeX formatting differences.
    For example: L_{S}(h) and L_S(h).
    """
    symbol = symbol.strip().strip("$").strip()
    symbol = symbol.replace(r"\left", "")
    symbol = symbol.replace(r"\right", "")

    symbol = re.sub(
        r"_\{([A-Za-z0-9])\}",
        r"_\1",
        symbol,
    )

    return re.sub(r"\s+", "", symbol)


def check_notation_links(data: dict) -> list[str]:
    """
    Check whether simple quantities defined on the
    left side of equations appear in the notation list.

    Only produces review warnings.
    """

    warnings = []

    notations = data.get("notations", [])
    formulas = data.get("formulas", [])

    if not isinstance(notations, list):
        return warnings

    if not isinstance(formulas, list):
        return warnings

    known_symbols = {
        normalize_math_symbol(item["symbol"])
        for item in notations
        if isinstance(item, dict)
        and isinstance(item.get("symbol"), str)
        and item["symbol"].strip()
    }

    # If there are no notation entries, skip this check.
    if not known_symbols:
        return warnings

    for index, formula in enumerate(formulas, start=1):
        if not isinstance(formula, dict):
            continue

        latex = formula.get("latex", "")

        if not isinstance(latex, str):
            continue

        relation = find_main_relation(latex)

        if relation is None:
            continue

        position, operator = relation
        lhs = latex[:position].strip()
        normalized_lhs = normalize_math_symbol(lhs)

        # Only check simple named quantities,
        # not arbitrary mathematical expressions.
        simple_quantity = re.fullmatch(
            r"(?:[A-Za-z]|\\(?:hat|widehat)\{[A-Za-z]\})"
            r"(?:_[A-Za-z0-9]+)?"
            r"(?:\([A-Za-z]\))?",
            normalized_lhs,
        )

        if not simple_quantity:
            continue

        if normalized_lhs not in known_symbols:
            warnings.append(
                f"formulas[{index}]: '{lhs}' has no matching "
                "notation entry. Review whether it needs "
                "a definition."
            )

    return warnings


def check_expectation_variables(latex: str) -> list[str]:
    """
    Flag a common supervised-learning notation issue:
    expectation samples x alone but uses y as a label.

    This is a targeted heuristic, not a general
    mathematical variable-binding checker.
    """
    warnings = []

    # Match expectations such as E_{x\sim D}
    x_only_expectation = re.search(
        r"\\mathbb\{E\}_\{x\s*\\sim\s*[^{}]+\}",
        latex,
    )

    # Look for y after the expectation's subscript.
    if x_only_expectation:
        expression = latex[x_only_expectation.end():]

        uses_y = re.search(
            r"(?<![A-Za-z\\])y(?![A-Za-z])",
            expression,
        )

        if uses_y:
            warnings.append(
                "Expectation samples x alone but uses y. "
                "Check whether the joint distribution "
                "(x,y) should be specified."
            )

    return warnings


def check_formula_source(latex: str) -> list[str]:
    """Flag suspicious source characters without interpreting or changing math."""
    warnings = []
    invisible = sorted({
        f"U+{ord(char):04X}" for char in latex
        if unicodedata.category(char) == "Cf"
    })
    mathematical = sorted({
        f"U+{ord(char):04X}" for char in latex
        if (0x1D400 <= ord(char) <= 0x1D7FF  # Mathematical alphanumeric symbols.
            or 0x2100 <= ord(char) <= 0x214F  # Letterlike symbols, including ell.
            or 0x2070 <= ord(char) <= 0x209F  # Superscripts and subscripts.
            or ord(char) in (0x00B2, 0x00B3, 0x00B9)
            or (ord(char) > 127 and unicodedata.category(char) == "Sm"))
    })
    if invisible:
        warnings.append(
            "contains invisible Unicode format characters ("
            + ", ".join(invisible) + "); review LaTeX source; no repair applied."
        )
    if mathematical:
        warnings.append(
            "contains Unicode mathematical typography ("
            + ", ".join(mathematical) + "); review LaTeX source; no repair applied."
        )
    return warnings


def validate_mental_model(data: dict) -> list[str]:
    """
    Check extracted mental-model content.

    Return warnings without deleting content.
    These checks do NOT guarantee mathematical correctness.
    """

    warnings = []

    if not isinstance(data, dict):
        return ["Mental model must be a dictionary."]

    for category, limit in LIMITS.items():
        items = data.get(category, [])

        if not isinstance(items, list):
            warnings.append(
                f"{category}: expected a list."
            )
            continue

        # Check category size
        if len(items) > limit:
            warnings.append(
                f"{category}: {len(items)} entries exceeds "
                f"the suggested maximum of {limit}."
            )

        for index, item in enumerate(items, start=1):
            location = f"{category}[{index}]"

            if not isinstance(item, dict):
                warnings.append(
                    f"{location}: expected an object."
                )
                continue

            # Check required fields
            for field in REQUIRED_FIELDS[category]:
                value = item.get(field)

                if not isinstance(value, str) or not value.strip():
                    warnings.append(
                        f"{location}: missing or empty '{field}'."
                    )

            # Check mathematical notation
            if category == "notations":
                symbol = item.get("symbol", "")

                if isinstance(symbol, str) and symbol.strip():
                    symbol = symbol.strip().strip("$").strip()

                    # Flag ordinary words used as symbols
                    if re.fullmatch(
                        r"[A-Za-z][A-Za-z ]{3,}", symbol
                    ):
                        warnings.append(
                            f"{location}: '{symbol}' looks like "
                            "a word, not a math symbol."
                        )

                    if "," in symbol:
                        warnings.append(
                            f"{location}: contains multiple symbols; "
                            "use one per entry."
                        )

            # Check formula structure
            if category == "formulas":
                latex = item.get("latex", "")

                if isinstance(latex, str) and latex.strip():
                    for issue in check_formula_source(latex):
                        warnings.append(f"{location}: {issue}")
                    latex = latex.strip()

                    
                    relation = find_main_relation(latex)

                    if relation is None:
                        warnings.append(
                            f"{location}: possible incomplete formula "
                            "(no main mathematical relationship)."
                        )
                    else:
                        position, operator = relation

                        left = latex[:position].strip()
                        right = latex[position + len(operator):].strip()

                        if not left or not right:
                            warnings.append(
                                f"{location}: formula has an "
                                "incomplete left or right side."
                            )


                    if latex.count("{") != latex.count("}"):
                        warnings.append(
                            f"{location}: unmatched LaTeX braces."
                        )


                    for issue in check_expectation_variables(latex):
                        warnings.append(f"{location}: {issue}")

    
    warnings.extend(check_notation_links(data))
    return warnings
