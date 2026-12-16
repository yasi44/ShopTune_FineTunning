"""Convert normalized Amazon catalog records into short cited fact blocks.

Each fact line has a stable, deterministic fact_id derived from the product,
label, and value. These blocks are the evidence surface used by later Task C
generation and retrieval code.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import typer


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return "; ".join(text for item in value if (text := _clean(item)))
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = str(value).strip()
    return re.sub(r"\s+", " ", text)


def _parse_facts_text(value: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    if value is None:
        return result
    text = str(value).strip()
    for line in text.splitlines():
        match = re.match(r"^([^:]+):\s*(.+)$", line)
        if match:
            key = re.sub(r"[^a-z]+", "_", match.group(1).strip().lower()).strip("_")
            result[key] = _clean(match.group(2))
    return result


def _parse_details(value: Any) -> dict[str, str]:
    if isinstance(value, Mapping):
        return {str(key).strip().lower(): _clean(item) for key, item in value.items()}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(key).strip().lower(): _clean(item) for key, item in parsed.items()}
    return {}


def _first(details: Mapping[str, str], aliases: Iterable[str]) -> str:
    for alias in aliases:
        value = details.get(alias)
        if value:
            return value
    return ""


def stable_fact_id(product_id: str, label: str, value: str) -> str:
    """Return a deterministic fact ID for one product fact line."""
    canonical = json.dumps(
        {"product_id": product_id, "label": label, "value": value},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def extract_fact_block(record: Mapping[str, Any]) -> dict[str, Any]:
    """Turn one normalized catalog row into a short list of labelled facts."""
    product_id = _clean(record.get("product_id") or record.get("id"))
    text_fields = _parse_facts_text(record.get("facts"))
    details = _parse_details(record.get("Details") or record.get("details"))

    title = _clean(record.get("title") or text_fields.get("title"))
    brand = _clean(
        record.get("brand")
        or record.get("Store")
        or record.get("store")
        or text_fields.get("brand")
        or details.get("brand")
        or details.get("manufacturer")
    )
    color = _clean(
        record.get("color")
        or text_fields.get("color")
        or details.get("color")
        or details.get("colour")
    )
    material = _clean(
        record.get("material") or text_fields.get("material") or details.get("material")
    )
    size = _clean(
        record.get("size")
        or text_fields.get("size")
        or _first(details, ("size", "unit count", "package dimensions", "length"))
    )

    facts: list[dict[str, str]] = []

    def add(label: str, value: str) -> None:
        value = _clean(value)
        if not value:
            return
        facts.append(
            {
                "fact_id": stable_fact_id(product_id, label, value),
                "label": label,
                "value": value,
            }
        )

    add("title", title)
    add("brand", brand)
    add("color", color)
    add("material", material)
    add("size", size)

    bullets: list[str] = []
    features = record.get("Features") or record.get("features")
    if isinstance(features, str):
        bullets.extend(part.strip() for part in re.split(r"[;\n]", features) if part.strip())
    elif isinstance(features, list | tuple):
        for item in features:
            bullets.extend(
                part.strip() for part in re.split(r"[;\n]", _clean(item)) if part.strip()
            )

    description = _clean(record.get("Description") or record.get("description"))
    if not bullets and description:
        bullets.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", description)
            if sentence.strip()
        )

    seen_bullets: set[str] = set()
    for bullet in bullets:
        bullet = _clean(bullet)
        if bullet in seen_bullets:
            continue
        seen_bullets.add(bullet)
        add("bullet", bullet)
        if len([fact for fact in facts if fact["label"] == "bullet"]) >= 8:
            break

    return {"product_id": product_id, "facts": facts}


def read_catalog(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL catalog records from disk."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{file_path}:{line_number}: line is not valid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{file_path}:{line_number}: catalog row must be an object")
            records.append(record)
    return records


def build_fact_blocks(
    catalog_path: str | Path | Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build fact blocks from a catalog path or iterable of catalog rows."""
    if isinstance(catalog_path, str | Path):
        records = read_catalog(catalog_path)
    else:
        records = [dict(record) for record in catalog_path]
    return [extract_fact_block(record) for record in records]


def write_fact_blocks(path: str | Path, blocks: Iterable[Mapping[str, Any]]) -> None:
    """Write fact blocks as UTF-8 JSONL."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as file:
        for block in blocks:
            file.write(json.dumps(block, ensure_ascii=False, sort_keys=True))
            file.write("\n")


def main(
    catalog_path: str = "data/interim/catalog.jsonl",
    output_path: str = "data/interim/catalog_facts.jsonl",
) -> None:
    """Create fact blocks from the normalized catalog."""
    write_fact_blocks(output_path, build_fact_blocks(catalog_path))


app = typer.Typer(add_completion=False)


@app.command()
def build(
    catalog_path: str = typer.Option("data/interim/catalog.jsonl", "--catalog-path"),
    output_path: str = typer.Option(
        "data/interim/catalog_facts.jsonl",
        "--output-path",
    ),
) -> None:
    """Build fact blocks for the catalog."""
    main(catalog_path=catalog_path, output_path=output_path)


if __name__ == "__main__":
    app()
