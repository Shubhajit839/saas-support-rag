import json
import re
from pathlib import Path

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

DOCS = Path("data/raw/supabase/apps/docs/content/guides")
SECTIONS = ["auth", "database", "storage"]
OUTPUT = Path("data/chunks.jsonl")

# Code blocks and inline code, which must not be cleaned
CODE = re.compile(r"(^[ \t]*```.*?^[ \t]*```[^\n]*$|`[^`\n]+`)", re.M | re.S)


def clean(text):
    parts = CODE.split(text)
    for i in range(0, len(parts), 2):  # even positions are normal text
        part = re.sub(r"\{/\*.*?\*/\}", "", parts[i], flags=re.S)  # comments
        part = re.sub(r"^(import|export)\s.*$", "", part, flags=re.M)
        parts[i] = re.sub(r"</?[A-Za-z$][^<>]*>", "", part)  # MDX tags
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def load(path):
    text = path.read_text(encoding="utf-8")
    title = path.stem
    front = re.match(r"\A---\n(.*?)\n---\n", text, flags=re.S)
    if front:
        found = re.search(r"^title:\s*(.+)$", front.group(1), flags=re.M)
        if found:
            title = found.group(1).strip().strip("'\"")
        text = text[front.end():]
    return title, clean(text)


splitter = RecursiveCharacterTextSplitter.from_language(
    Language.MARKDOWN, chunk_size=1200, chunk_overlap=150
)

files = [p for s in SECTIONS for p in sorted((DOCS / s).rglob("*.mdx"))]
count = 0

with OUTPUT.open("w", encoding="utf-8") as out:
    for path in files:
        title, body = load(path)
        for piece in splitter.split_text(body):
            record = {
                "id": count,
                "title": title,
                "source": path.relative_to(DOCS).as_posix(),
                "text": f"{title}\n\n{piece}",
            }
            out.write(json.dumps(record) + "\n")
            count += 1

print(f"Files: {len(files)}")
print(f"Chunks: {count}")