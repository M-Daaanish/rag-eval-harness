"""Make cleaned copies of the Playwright docs to use as the chatbot's knowledge.

The raw docs repeat every code sample in JavaScript, Python, Java and C#. We keep JavaScript only.
What gets removed:
  1. code blocks written in Python, Java or C#
  2. whole sections the docs mark as not for JavaScript (a "* langs:" line without "js")
  3. the "* langs:" marker lines themselves
Reference markers like [`method: Page.getByText`] become `Page.getByText`.
The raw files are never changed; cleaned copies go to a separate folder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# The 19 pages used as the corpus.
CORPUS_FILES = (
    "intro-js.md", "writing-tests-js.md", "locators.md", "input.md",
    "test-assertions-js.md", "actionability.md", "test-configuration-js.md",
    "running-tests-js.md", "debug.md", "test-retries-js.md",
    "test-timeouts-js.md", "test-parallel-js.md", "test-reporters-js.md",
    "best-practices-js.md", "test-fixtures-js.md", "auth.md", "mock.md",
    "pom.md", "ci.md",
)

OTHER_LANGUAGES = {"python", "java", "csharp"}

# Matches [`method: Page.getByText`] and keeps `Page.getByText`.
# A link target right after it, like (#locate-by-title), is removed too.
REFERENCE_LINK = re.compile(r"\[`(?:method|property|option|event): ([^`]+)`\](?:\([^)]*\))?")


@dataclass
class CleanReport:
    """What happened to one file."""

    name: str
    words_before: int
    words_after: int
    dropped_sections: list[str] = field(default_factory=list)


def heading_level(line: str) -> int:
    """2 for '## Title'; 0 if the line is not a heading."""
    hashes = len(line) - len(line.lstrip("#"))
    return hashes if hashes <= 6 else 0


def _fence_languages(fence_line: str) -> set[str]:
    """Languages named on a code fence line: '```bash lang=java' gives {'bash', 'java'}."""
    return {word.split("=")[-1] for word in fence_line.strip("` ").split()}


def clean_markdown(text: str) -> tuple[str, list[str]]:
    """Return the cleaned text and the headings of the sections that were dropped."""
    kept: list[str] = []
    dropped: list[str] = []
    in_code = False        # inside a ``` block?
    drop_code = False      # is that block in Python, Java or C#?
    skip_level = 0         # above 0 while a non-JavaScript section is being dropped

    for line in text.split("\n"):
        # Work out whether this line belongs to a code block we drop.
        is_fence = line.lstrip().startswith("```")
        if is_fence and not in_code:                  # a block starts
            in_code = True
            drop_code = bool(OTHER_LANGUAGES & _fence_languages(line))
            drop_line = drop_code
        elif is_fence:                                # the block ends
            in_code = False
            drop_line = drop_code
        else:                                         # normal line, or a line inside a block
            drop_line = in_code and drop_code

        # While skipping a section, stop at the next heading of the same or a higher level.
        if skip_level:
            inside_code = in_code or is_fence
            if not inside_code and 0 < heading_level(line) <= skip_level:
                skip_level = 0
            else:
                continue

        if drop_line:
            continue

        # "* langs: java, python" marks a section that is not for JavaScript.
        if line.startswith("* langs:"):
            languages = {word.strip(",") for word in line.split()[2:]}
            if "js" not in languages:
                heading = kept.pop() if kept else ""  # the heading just above the marker
                skip_level = heading_level(heading)
                dropped.append(heading.strip() or "(empty heading)")
            continue                                  # the marker line is never kept

        kept.append(REFERENCE_LINK.sub(r"`\1`", line))

    return "\n".join(kept), dropped


def build_corpus(src_dir: Path, out_dir: Path, files: tuple[str, ...] = CORPUS_FILES) -> list[CleanReport]:
    """Clean every file in `files` from src_dir into out_dir."""
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"Docs folder not found: {src_dir}\n"
            "Run 'make fetch-docs' to download the pinned Playwright docs, "
            "or set PLAYWRIGHT_DOCS to an existing docs/src folder."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in files:
        raw = (src_dir / name).read_text(encoding="utf-8")
        cleaned, dropped = clean_markdown(raw)
        (out_dir / name).write_text(cleaned, encoding="utf-8")
        reports.append(CleanReport(name, len(raw.split()), len(cleaned.split()), dropped))
    return reports
