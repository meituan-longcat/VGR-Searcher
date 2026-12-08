"""Extract readable text from bounded public documents."""

from io import BytesIO
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from pypdf import PdfReader

from net import BlockedPublicURL, fetch_public
from source_policy import blocked_page, blocked_source_url
from summary_content import NO_TEXT_MESSAGE


def read_page(url):
    try:
        reply = fetch_public(url, check_sources=True)
    except BlockedPublicURL:
        return blocked_page(url)
    page = {"url": reply.url, "title": ""}
    if reply.status_code != 200:
        return {**page, "text": f"The requested page returned HTTP {reply.status_code}.",
                "error_status": "HTTP_ERROR"}
    media_type = reply.headers.get("Content-Type", "").split(";", 1)[0].lower().strip()
    if media_type == "application/pdf" or reply.content.startswith(b"%PDF-"):
        document = PdfReader(BytesIO(reply.content))
        page["title"] = (document.metadata.title if document.metadata else "") or ""
        texts = []
        length = 0
        for sheet in document.pages:
            text = sheet.extract_text() or ""
            texts.append(text)
            length += len(text)
            if length >= 250_000:
                break
        page["text"] = "\n".join(texts).strip()
    elif media_type in ("text/html", "application/xhtml+xml") or (
        not media_type and reply.content.lstrip().startswith(b"<")
    ):
        soup = BeautifulSoup(reply.content, "html.parser")
        for tag in soup.select('link[rel~="canonical"], meta[property="og:url"], meta[name="citation_pdf_url"]'):
            target = tag.get("href") or tag.get("content")
            if target and blocked_source_url(urljoin(reply.url, target)):
                return blocked_page(url)
        page["title"] = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup.select("script, style, template, noscript, head, title"):
            tag.decompose()
        for anchor in soup.select("a[href]"):
            label = anchor.get_text(" ", strip=True)
            target = urljoin(reply.url, anchor["href"])
            if label and urlsplit(target).scheme in ("http", "https") and not blocked_source_url(target):
                anchor.replace_with(f"{label} ({target})")
        page["text"] = soup.get_text("\n", strip=True)
    elif media_type.startswith("text/") or media_type in ("application/json", "application/xml"):
        from bs4 import UnicodeDammit

        page["text"] = UnicodeDammit(reply.content).unicode_markup or ""
    if not page.get("text"):
        return {**page, "text": NO_TEXT_MESSAGE, "error_status": "NON_TEXT_CONTENT"}
    return page
