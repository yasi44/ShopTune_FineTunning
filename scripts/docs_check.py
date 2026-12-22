"""Check repository Markdown links and unresolved placeholder wording."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".conda",
    ".pytest_cache",
    ".pytest-tmp",
    "node_modules",
    "build",
    "dist",
}
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
WORD_PATTERN = re.compile(r"\b(?:TODO|MISSING)\b", re.IGNORECASE)


def markdown_files() -> list[Path]:
    """Return project Markdown files, excluding environments and build output."""
    return sorted(
        path
        for path in ROOT.rglob("*.md")
        if not any(part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts)
    )


def heading_anchors(text: str) -> set[str]:
    """Build the common GitHub heading slugs for a Markdown document."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in text.splitlines():
        match = HEADING.match(line)
        if match is None:
            continue
        title = re.sub(r"`([^`]*)`", r"\1", match.group(1))
        slug = re.sub(r"[^\w -]", "", title.lower(), flags=re.UNICODE)
        slug = re.sub(r"[ -]+", "-", slug).strip("-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def main() -> int:
    files = markdown_files()
    errors: list[str] = []
    contents = {path: path.read_text(encoding="utf-8") for path in files}

    for path, text in contents.items():
        relative = path.relative_to(ROOT)
        for match in WORD_PATTERN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            errors.append(f"{relative}:{line}: unresolved placeholder marker")

        for match in MARKDOWN_LINK.finditer(text):
            target = match.group(1) or match.group(2) or ""
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            link_path = unquote(parsed.path)
            anchor = unquote(parsed.fragment)
            destination = (path.parent / link_path).resolve() if link_path else path.resolve()
            line = text.count("\n", 0, match.start()) + 1
            label = f"{relative}:{line}: {target}"
            if not destination.is_relative_to(ROOT):
                errors.append(f"{label}: path escapes repository")
                continue
            if not destination.is_file():
                errors.append(f"{label}: target does not exist")
                continue
            if anchor and destination.suffix.lower() == ".md":
                destination_text = contents.get(destination)
                if destination_text is None:
                    destination_text = destination.read_text(encoding="utf-8")
                if anchor not in heading_anchors(destination_text):
                    errors.append(f"{label}: heading anchor does not exist")

    if errors:
        print("Documentation check failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"Documentation check passed for {len(files)} Markdown files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
