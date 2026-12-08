"""Bounded public HTTP downloads and application logging."""

import ipaddress
import logging
import os
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import certifi
import requests
import urllib3

from error_diagnostics import sanitize_diagnostics
from source_policy import blocked_source_url


class FrameworkError(Exception):
    """Infrastructure request failure, distinct from a valid empty tool result."""

    def __init__(self, *args, diagnostics=None):
        super().__init__(*args)
        self.diagnostics = sanitize_diagnostics(diagnostics)


def setup_logging(log_dir=None):
    logger = logging.getLogger("search_agent")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handlers = [logging.StreamHandler()]
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_dir, "run.log"), encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class BlockedPublicURL(ValueError):
    """The requested URL or a redirect target is ineligible for public fetching."""


@dataclass
class Download:
    status_code: int
    url: str
    headers: object
    content: bytes


def _public_pool(parts):
    if (parts.scheme not in ("http", "https") or not parts.hostname or
            parts.username is not None or parts.password is not None):
        raise BlockedPublicURL("A public HTTP(S) URL is required.")
    host = parts.hostname.encode("idna").decode("ascii")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(record[4][0]) for record in records]
    if not addresses or any(not ip.is_global or ip.is_multicast or
                            (ip.version == 6 and (ip.sixtofour or ip.teredo))
                            for ip in addresses):
        raise BlockedPublicURL("This host does not resolve to a public address.")
    # Connect to the checked address, preserving TLS SNI and certificate hostname checks.
    address = str(addresses[0])
    if parts.scheme == "https":
        return urllib3.HTTPSConnectionPool(address, port, server_hostname=host,
                                           assert_hostname=host, cert_reqs="CERT_REQUIRED",
                                           ca_certs=certifi.where())
    return urllib3.HTTPConnectionPool(address, port)


def fetch_public(url, *, check_sources=False, max_bytes=16 * 1024 * 1024):
    for _ in range(6):
        if urlsplit(url).scheme not in {"http", "https"}:
            raise BlockedPublicURL("A public HTTP(S) URL is required.")
        url = requests.Request("GET", url).prepare().url
        if check_sources and blocked_source_url(url):
            raise BlockedPublicURL("Source blocked by evaluation source policy.")
        parts = urlsplit(url)
        pool = _public_pool(parts)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        try:
            with pool.urlopen("GET", target, headers={
                "Host": parts.netloc.encode("idna").decode("ascii"),
                "User-Agent": "Mozilla/5.0 (compatible; MultimodalResearch/1.0)",
                "Accept-Encoding": "identity",
            }, redirect=False, retries=False, preload_content=False,
                timeout=urllib3.Timeout(connect=10, read=30)) as reply:
                if reply.status in (301, 302, 303, 307, 308) and reply.headers.get("Location"):
                    url = urljoin(url, reply.headers["Location"])
                    continue
                if reply.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("Unsupported content encoding for bounded download.")
                data = reply.read(max_bytes + 1, decode_content=False)
                if len(data) > max_bytes:
                    raise ValueError("Public resource exceeds the download limit.")
                return Download(reply.status, url, reply.headers, data)
        finally:
            pool.close()
    raise ValueError("Too many redirects.")

