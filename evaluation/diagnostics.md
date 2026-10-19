# Inspecting one canonical extraction

Diagnostics are **off by default**. Only `THROUGHLINE_EXTRACTION_DIAGNOSTICS=1`
enables them; unset, `0`, and `true` do not. They do not change extraction
instructions, canonical data, parsing rules, or LaTeX. Do not use these files as
proof that the mathematical content is correct.

## Run Q02 once on your Mac

From your local repository, with your usual application Python environment active:

```bash
git fetch origin
git switch fix/canonical-representation-diagnostics
THROUGHLINE_SESSION_ID="pilot-q02-$(uuidgen)" THROUGHLINE_EXTRACTION_DIAGNOSTICS=1 python app_canonical.py
```

Use a fresh browser page for the canonical app on local port 7861. Submit exactly:

> Why is true error defined as an expectation over a probability distribution?
> Does that mean every possible example is equally likely?

Wait for the sidebar to complete or fail, save the visible answer/sidebar output
in your pilot record, then stop the app with Control-C. Do not send another
question in that process if you want evidence for only one extraction. The UUID
creates a new conversation session without deleting previous history. Keep your
existing tutor and extractor provider settings fixed; manually submitting a
question to Nebius can incur charges.

Each extraction reaching the parser creates a uniquely named JSON file in
`.throughline_diagnostics/` beside the application. This directory is gitignored.
New directories have mode 0700 and evidence files mode 0600. Inspect the local
file in your editor; do not commit it or paste it into shared logs. Although no
request objects, API keys, authorization headers, or environment dumps are saved,
the model output itself may contain private learner content.

The file records:

- `raw_response`: the exact extraction message content, before parsing. It is a
  string inside the evidence JSON even when the model's JSON is malformed.
- `raw_response_repr`: Python's escaped representation of that same content.
- `parsed_notations`: notation entries after canonical parsing/validation.
- `parsed_latex`: formula IDs, exact LaTeX strings, and their Python repr values.
- `formula_markdown` and `formula_markdown_repr`: the formula section produced by
  the same pure renderer used by the app. Offline integration tests compare this
  with the actual generator output; this is not a browser screenshot or DOM dump.
- `stage`: `rendered`, `parse_failed`, or `diagnostic_render_failed`. Parse failures
  retain the raw response, error type, and JSON line/column when available, but
  cannot provide parsed fields. Canonical validation failures include
  `validation_errors` with locations, types, and messages, excluding input values
  and exception context. The full exception text is not recorded.

Files contain no additional model calls. The optional renderer probe and file
write are best effort; a failure does not replace parsed data or change the app's
normal error handling. Diagnostic content is not printed to shared logs. If no
file appears, verify the flag and directory permissions: a request that fails
before reaching the parser (including an incomplete Nebius response rejected by
the existing finish-reason check) also has no diagnostic record.

## Read the evidence in order

1. **Model output:** Does the raw response omit `notations`, provide `[]`, or
   already contain damaged LaTeX? Compare it with the saved tutor answer. A
   notation omission at this stage is an extraction problem, not lost rendering.
   The schema requires the notation field; `notations: []` remains valid, but
   omitting the field now fails canonical validation.
2. **Parsing:** Correct JSON encodes a single LaTeX backslash as `\\`. After one
   JSON decode the LaTeX string should have one backslash. Python repr displays
   that one backslash as `\\` too; the raw-response repr has another escaping
   layer. Do not compare visible slash counts across layers without decoding.
   A single unescaped `\mathbb`, `\sum`, `\ell`, or `\sqrt` in raw JSON is invalid.
   Some underescaped sequences are legal JSON but wrong math: `\frac` starts
   with the form-feed escape `\f`, and `\right` starts with carriage return `\r`.
   Parsed LaTeX containing C0/C1 control characters is now rejected before
   whitespace trimming. Inspect `raw_response_repr` and `validation_errors`
   (for example, `U+0009`); failed validation has no accepted `parsed_latex`.
   These are JSON decoding semantics, not evidence that the parser arbitrarily
   removed a backslash. Literal unescaped control characters in raw JSON fail
   even earlier, during JSON decoding.
3. **Markdown:** If parsed LaTeX is correct but the formula Markdown changes it,
   investigate the renderer. Dollar delimiters wrapping a formula are expected;
   loss of a command is not. This instrumentation does not repair either case.
4. **Frontend:** If parsed LaTeX and generated Markdown are intact and valid,
   compare them with the visible sidebar and browser response payload. A
   discrepancy here points toward frontend math handling; confirm using a fixed
   local fixture and record the Gradio version. Python string tests alone cannot
   establish that browser rendering works. Text outside math delimiters and
   mathematically invalid TeX are separate possibilities to check.

Preserve the original diagnostic file when reporting a failure. Evidence is
collected for diagnosis, not automatically scored or repaired.
