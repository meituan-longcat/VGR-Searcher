"""Deterministic source filtering for text search and page reading."""

import posixpath
import re
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

POLICY_VERSION = "hf-github-api-and-confirmed-benchmark-sources-v4"
BLOCKED_DOMAINS = ("huggingface.co", "hf.co", "api.github.com")
CONFIRMED_BENCHMARK_DOCUMENTS = (
    {
        "key": "mm-browsecomp",
        "title": "MM-BrowseComp: A Comprehensive Benchmark for Multimodal Browsing Agents",
        "arxiv_id": "2508.13186",
        "openreview_ids": ("zIT4MLbjlO",),
        "openreview_pdf_paths": ("/pdf/673f9d9ff963814f1791a0dd3a235750dbf5a5e8.pdf",),
        "github_repos": ("MMBrowseComp/MM-BrowseComp",),
        "page_trees": (("anonymous.4open.science", "/r/MMBC-D351"),),
    },
    {
        "key": "neos-mmbc-case-study",
        "title": "Neos: Learning to Interleave Search and Visual Reasoning",
        "arxiv_id": "2610.17043",
        "openreview_ids": (),
        "openreview_pdf_paths": (),
        "github_repos": ("Accio-Lab/Neos",),
        "page_trees": (("accio-lab.github.io", "/Neos"),),
    },
    {
        "key": "browsecomp-v3",
        "title": "BrowseComp-V3: A Visual, Vertical, and Verifiable Benchmark for Multimodal Browsing Agents",
        "arxiv_id": "2602.12876",
        "openreview_ids": (),
        "openreview_pdf_paths": (),
        "github_repos": ("Halcyon-Zhang/BrowseComp-V3",),
        "page_trees": (("halcyon-zhang.github.io", "/BrowseComp-V3"),),
    },
    {
        "key": "browsecomp-vl-webwatcher",
        "title": "WebWatcher: Breaking New Frontiers of Vision-Language Deep Research Agent",
        "arxiv_id": "2508.05748",
        "openreview_ids": (),
        "openreview_pdf_paths": (
            "/pdf/d125d856863c3ff9fc6dc2fadab05a1cc5557d01.pdf",
            "/pdf/a7b1531e37212d42d676517d21f1d1930ad2177a.pdf",
        ),
        "github_repos": (),
        "github_trees": (
            ("Alibaba-NLP/DeepResearch", "WebAgent/WebWatcher"),
            ("Alibaba-NLP/WebAgent", "WebWatcher"),
        ),
        "page_trees": (),
    },
    {
        "key": "mmsearch-plus",
        "title": "MMSearch-Plus: Benchmarking Provenance-Aware Search for Multimodal Browsing Agents",
        "arxiv_id": "2508.21475",
        "openreview_ids": ("VGYgG2GH0d",),
        "openreview_pdf_paths": (),
        "github_repos": ("mmsearch-plus/MMSearch-Plus",),
        "page_trees": (("mmsearch-plus.github.io", "/"),),
    },
)
_PAPER_IDS = frozenset((d["arxiv_id"] for d in CONFIRMED_BENCHMARK_DOCUMENTS))
_ARXIV_HOSTS = frozenset(("arxiv.org", "www.arxiv.org", "export.arxiv.org"))
_ALPHAXIV_HOSTS = frozenset(("alphaxiv.org", "www.alphaxiv.org"))
_ARXIV_PATH = re.compile(
    "/(?:abs|pdf|html|src|e-print)/(\\d{4}\\.\\d{4,5})(?:v\\d+)?(?:\\.pdf)?(?:/.*)?$"
)
_ALPHAXIV_PATH = re.compile(
    "/(?:[a-z]{2}(?:-[a-z]{2})?/)?(?:abs|overview|replicate)/(\\d{4}\\.\\d{4,5})(?:v\\d+)?(?:/.*)?$",
    re.I,
)
_DOI_PATH = re.compile("/10\\.48550/arxiv\\.(\\d{4}\\.\\d{4,5})(?:v\\d+)?/?$", re.I)
BLOCKED_MESSAGE = (
    "Source blocked by evaluation source policy. Please use another source."
)
BLOCKED_TITLE = "[evaluation source policy]"
_URL_KEYS = (
    "url",
    "final_url",
    "resolved_url",
    "redirect_url",
    "request_url",
    "source_url",
    "canonical_url",
    "citation_pdf_url",
)
_NESTED_KEYS = (
    "result",
    "parsed_result",
    "page",
    "document",
    "parsed_page",
    "parse_result",
    "metadata",
)


def _under_path(path, root):
    return root == "/" or path == root or path.startswith(root + "/")


def _github_tree(host, path, repo, subtree):
    root = "/" + repo.lower() + "/"
    if not path.lower().startswith(root):
        return False
    tail = path[len(root) :]
    if host in ("github.com", "www.github.com"):
        (route, sep, tail) = tail.partition("/")
        if not sep or route not in ("tree", "blob", "raw", "blame", "commits"):
            return False
    elif host != "raw.githubusercontent.com":
        return False
    if tail.startswith(("refs/heads/", "refs/tags/")):
        tail = tail.split("/", 2)[2]
    (ref, sep, file_path) = tail.partition("/")
    return bool(ref and sep and _under_path(file_path, subtree))


def _confirmed_document(host, parsed):
    path = posixpath.normpath("/" + unquote(parsed.path).lstrip("/"))
    pattern = (
        _ARXIV_PATH
        if host in _ARXIV_HOSTS
        else _ALPHAXIV_PATH
        if host in _ALPHAXIV_HOSTS
        else _DOI_PATH
        if host in ("doi.org", "dx.doi.org")
        else None
    )
    match = pattern.fullmatch(path) if pattern else None
    if match and match.group(1) in _PAPER_IDS:
        return True
    query = parse_qsl(parsed.query)
    for doc in CONFIRMED_BENCHMARK_DOCUMENTS:
        if host in ("openreview.net", "www.openreview.net"):
            if path in doc["openreview_pdf_paths"]:
                return True
            if path in ("/forum", "/pdf", "/attachment", "/notes") and any(
                (
                    key == "id" and value in doc["openreview_ids"]
                    for (key, value) in query
                )
            ):
                return True
        for repo in doc["github_repos"]:
            root = "/" + repo.lower()
            if host in (
                "github.com",
                "www.github.com",
                "raw.githubusercontent.com",
                "codeload.github.com",
            ):
                if _under_path(path.lower(), root) or path.lower() == root + ".git":
                    return True
        if any(
            (
                _github_tree(host, path, repo, subtree)
                for (repo, subtree) in doc.get("github_trees", ())
            )
        ):
            return True
        if any(
            (host == h and _under_path(path, root) for (h, root) in doc["page_trees"])
        ):
            return True
    return False


def blocked_source_url(url, _depth=0):
    """Match configured source identities and explicit redirect wrappers, not answer text."""
    if not isinstance(url, str) or not url.strip():
        return False
    if _depth > 5:
        return True
    value = url.strip().replace("\\", "/")
    try:
        parsed = urlsplit(
            value if "://" in value or value.startswith("//") else "//" + value
        )
        host = (
            unquote(parsed.hostname or "")
            .rstrip(".")
            .encode("idna")
            .decode("ascii")
            .lower()
        )
    except (ValueError, UnicodeError):
        return False
    if any(
        (host == domain or host.endswith("." + domain) for domain in BLOCKED_DOMAINS)
    ):
        return True
    if _confirmed_document(host, parsed):
        return True
    for key, target in parse_qsl(parsed.query):
        if key.lower() not in {
            "url",
            "q",
            "target",
            "redirect",
            "redirect_url",
            "redirect_uri",
            "u",
            "dest",
            "destination",
        }:
            continue
        for _ in range(3):
            decoded = unquote(target)
            if decoded == target:
                break
            target = decoded
        if target.startswith(("http://", "https://", "//")) and blocked_source_url(
            target, _depth + 1
        ):
            return True
        if target.startswith("/") and blocked_source_url(
            urljoin(parsed.geturl(), target), _depth + 1
        ):
            return True
    if host == "r.jina.ai" and blocked_source_url(
        unquote(parsed.path.lstrip("/")), _depth + 1
    ):
        return True
    return False


def blocked_page_metadata(item):
    if not isinstance(item, dict):
        return False
    if any((blocked_source_url(item.get(key)) for key in _URL_KEYS)):
        return True
    return any((blocked_page_metadata(item.get(key)) for key in _NESTED_KEYS))


def blocked_page(url):
    return {"url": url, "title": BLOCKED_TITLE, "text": BLOCKED_MESSAGE}


def sanitize_browse_response(value):
    if isinstance(value, list):
        return [sanitize_browse_response(item) for item in value]
    if isinstance(value, dict):
        if blocked_page_metadata(value):
            url = next(
                (
                    value.get(k)
                    for k in _URL_KEYS
                    if isinstance(value.get(k), str) and value[k]
                ),
                "blocked-source",
            )
            return blocked_page(url)
        return {
            key: sanitize_browse_response(item)
            if isinstance(item, (dict, list))
            else item
            for (key, item) in value.items()
        }
    return value
