from rag_eval.corpus import REFERENCE_LINK, clean_markdown, heading_level


def test_drops_python_java_csharp_code_but_keeps_javascript():
    text = "Intro\n```js\nconst a = 1;\n```\n```python\nprint(1)\n```\n```java\nint a;\n```\n```csharp\nvar a;\n```\nEnd"
    cleaned, dropped = clean_markdown(text)
    assert "const a" in cleaned
    assert "print(1)" not in cleaned and "int a" not in cleaned and "var a" not in cleaned
    assert cleaned.count("```") == 2          # fences stay balanced
    assert dropped == []


def test_drops_fence_with_language_after_equals_sign():
    cleaned, _ = clean_markdown("```bash tab=bash-bash lang=java\nmvn test\n```\nafter")
    assert "mvn" not in cleaned and "after" in cleaned


def test_drops_whole_section_not_marked_for_js_and_keeps_the_next_one():
    text = "## Java only\n* langs: java\n\nJava text\n\n## Everyone\n\nShared text\n"
    cleaned, dropped = clean_markdown(text)
    assert "Java text" not in cleaned and "Shared text" in cleaned
    assert "* langs:" not in cleaned
    assert dropped == ["## Java only"]


def test_keeps_section_marked_for_js():
    cleaned, dropped = clean_markdown("## Both\n* langs: js, python\n\nText\n")
    assert "Text" in cleaned and dropped == []


def test_langs_marker_with_nothing_above_does_not_crash():
    cleaned, dropped = clean_markdown("* langs: java\nstray")
    assert dropped == ["(empty heading)"]


def test_reference_links_become_plain_code():
    assert REFERENCE_LINK.sub(r"`\1`", "see [`method: Page.getByText`](#locate-by-text) now") == "see `Page.getByText` now"
    assert REFERENCE_LINK.sub(r"`\1`", "[`option: timeout`]") == "`timeout`"


def test_heading_level():
    assert heading_level("## Title") == 2
    assert heading_level("plain") == 0
    assert heading_level("#######") == 0
