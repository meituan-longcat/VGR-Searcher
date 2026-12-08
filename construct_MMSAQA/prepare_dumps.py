"""Build graph inputs and article evidence from public Wikimedia dumps."""

import bz2
import gzip
import json
from pathlib import Path
from contextlib import nullcontext
import re
import sqlite3
from urllib.parse import quote
import xml.etree.ElementTree as ET

import mwparserfromhell


def open_dump(path):
    path = Path(path)
    opener = (
        bz2.open
        if path.suffix == ".bz2"
        else gzip.open
        if path.suffix == ".gz"
        else open
    )
    return opener(path, "rb")


def entity_id(title, *, article=False):
    title = str(title).strip().split("#", 1)[0].replace(" ", "_")
    if not title or (not article and ":" in title):
        return None
    return "/" + title[0].upper() + title[1:]


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_wikidata(path, db):
    db.execute("CREATE TABLE wikidata (entity TEXT PRIMARY KEY, qid TEXT, p31 TEXT)")
    count = 0
    with open_dump(path) as stream:
        for line in stream:
            line = line.decode("utf-8").strip().rstrip(",")
            if not line or line in ("[", "]"):
                continue
            item = json.loads(line)
            title = item.get("sitelinks", {}).get("enwiki", {}).get("title")
            entity = entity_id(title, article=True) if title else None
            if not entity:
                continue
            types = []
            for claim in item.get("claims", {}).get("P31", []):
                if claim.get("rank") == "deprecated":
                    continue
                value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                if isinstance(value, dict) and value.get("id"):
                    types.append(value["id"])
            db.execute(
                "INSERT OR REPLACE INTO wikidata VALUES (?,?,?)",
                (entity, item["id"], "|".join(sorted(set(types)))),
            )
            count += 1
            if count % 10000 == 0:
                db.commit()
    db.commit()
    return count


def parse_article(wikitext):
    """Extract explicit links and captioned File links, without template expansion."""
    code = mwparserfromhell.parse(wikitext)
    targets, images = set(), []
    for link in code.filter_wikilinks(recursive=True):
        title = str(link.title).strip()
        if title.lower().startswith(("file:", "image:")):
            filename = title.split(":", 1)[1].strip().replace(" ", "_")
            if not filename or not link.text:
                continue
            # Image options precede the last pipe-delimited caption.
            caption_nodes = []
            for node in link.text.nodes:
                if isinstance(node, mwparserfromhell.nodes.Text) and "|" in str(node):
                    caption_nodes = [str(node).rsplit("|", 1)[1]]
                else:
                    caption_nodes.append(str(node))
            caption_code = mwparserfromhell.parse("".join(caption_nodes))
            caption = caption_code.strip_code().strip()
            if not caption or re.fullmatch(
                r"(?:thumb|thumbnail|frame|frameless|border|left|right|center|none|\d+px|upright(?:=[\d.]+)?)",
                caption,
                re.I,
            ):
                continue
            links = []
            for caption_link in caption_code.filter_wikilinks(recursive=True):
                target = entity_id(caption_link.title)
                if target:
                    links.append(
                        {"url": "https://en.wikipedia.org/wiki/" + quote(target[1:])}
                    )
            # The public redirect resolves both Commons and enwiki-local files.
            url = (
                "https://en.wikipedia.org/wiki/Special:FilePath/"
                + quote(filename, safe="")
                + "?width=1280"
            )
            images.append(dict(urls=[url], caption=caption, links=links))
        else:
            target = entity_id(title.lstrip(":"))
            if target:
                targets.add(target)
    text = code.strip_code()
    for image in images:
        text += "\n" + image["caption"] + "\n![](" + image["urls"][0] + ")\n"
    return sorted(targets), images, text


def import_text_records(paths, db):
    """Read directed source-to-target links from normalized page records."""
    from build_image_graph_index import wiki_url_to_url_unified

    for path in paths:
        with open_dump(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                source = wiki_url_to_url_unified(record["url_unified"])
                if source is None:
                    continue
                targets = (
                    wiki_url_to_url_unified(link.get("url_unified") or link.get("url"))
                    for link in record["subchains"]
                )
                db.executemany("INSERT OR IGNORE INTO links VALUES (?,?)",
                               ((source, t) for t in targets if t and t != source))
        db.commit()


def prepare(wikipedia, wikidata, output, text_records=None, image_records=None):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preparation requires a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    stats = dict(pages=0, non_articles=0, redirects=0, images=0, seeds=0)
    with sqlite3.connect(output / "pages.sqlite") as db:
        stats["wikidata_entities"] = load_wikidata(wikidata, db)
        db.executescript("""CREATE TABLE pages (entity TEXT PRIMARY KEY, title TEXT, text TEXT, revision_id TEXT,
                            page_id TEXT, qid TEXT, p31 TEXT);
                         CREATE TABLE links (source TEXT, target TEXT, PRIMARY KEY(source,target));""")
        with (
            open_dump(wikipedia) as stream,
            (nullcontext(None) if image_records else
             (output / "image_records.jsonl").open("w", encoding="utf-8")) as image_out,
        ):
            events = ET.iterparse(stream, events=("start", "end"))
            _, root = next(events)
            for event, page in events:
                if event != "end" or page.tag.rsplit("}", 1)[-1] != "page":
                    continue
                title = page.findtext("{*}title", "")
                entity = entity_id(title, article=True)
                if page.findtext("{*}ns") != "0" or not entity:
                    stats["non_articles"] += 1
                elif page.find("{*}redirect") is not None:
                    stats["redirects"] += 1
                else:
                    revision = page.find("{*}revision")
                    if revision is None:
                        raise ValueError(
                            "Page without a revision; use a pages-articles XML dump"
                        )
                    content = revision.findtext("{*}text", "")
                    targets, images, text = parse_article(content)
                    meta = db.execute(
                        "SELECT qid,p31 FROM wikidata WHERE entity=?", (entity,)
                    ).fetchone() or (None, "")
                    page_id = page.findtext("{*}id")
                    db.execute(
                        "INSERT INTO pages VALUES (?,?,?,?,?,?,?)",
                        (
                            entity,
                            title,
                            text,
                            revision.findtext("{*}id"),
                            page_id,
                            *meta,
                        ),
                    )
                    if not text_records:
                        db.executemany(
                            "INSERT OR IGNORE INTO links VALUES (?,?)",
                            [(entity, t) for t in targets if t != entity],
                        )
                    if image_out is not None:
                        write_jsonl(
                            image_out,
                            dict(
                                id=page_id,
                                url="https://en.wikipedia.org/wiki/" + quote(entity[1:]),
                                title=title,
                                wikidata_id=meta[0],
                                images=images,
                            ),
                        )
                    stats["pages"] += 1
                    stats["images"] += len(images)
                    if stats["pages"] % 10000 == 0:
                        db.commit()
                page.clear()
                root.clear()
        if text_records:
            import_text_records(text_records, db)
        db.execute("CREATE INDEX links_target ON links(target,source)")
        db.execute(
            "CREATE TABLE degrees AS SELECT target,COUNT(*) AS degree FROM links GROUP BY target"
        )
        db.execute("CREATE UNIQUE INDEX degrees_target ON degrees(target)")
        stats["text_graph"] = dict(
            nodes=stats["pages"], edges=db.execute("SELECT COUNT(*) FROM links").fetchone()[0]
        )
        with (output / "seeds.jsonl").open("w", encoding="utf-8") as seeds:
            for entity, qid, p31 in db.execute(
                "SELECT entity,qid,p31 FROM pages WHERE qid IS NOT NULL ORDER BY entity"
            ):
                if {"Q4167410", "Q13406463"}.isdisjoint(p31.split("|")):
                    write_jsonl(seeds, dict(seed=entity, wikidata_id=qid,
                                           domain=p31.split("|")[0] or "general"))
                    stats["seeds"] += 1
        db.commit()
    from build_image_graph_index import build_index

    stats["image_graph"] = build_index(
        image_records or [str(output / "image_records.jsonl")],
        str(output / "image_graph/image_graph.sqlite"),
        commit_every=10000,
    )
    # Record public dump identifiers, not workstation paths.
    stats["inputs"] = dict(wikipedia=Path(wikipedia).name, wikidata=Path(wikidata).name)
    stats["graph_sources"] = dict(
        text=[Path(p).name for p in text_records] if text_records else "explicit_wikitext_links",
        image=[Path(p).name for p in image_records] if image_records else "explicit_wikitext_caption_links",
    )
    stats["article_extraction"] = (
        "namespace 0, no redirects; explicit captioned file links; no template expansion"
    )
    (output / "preparation.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    return stats
