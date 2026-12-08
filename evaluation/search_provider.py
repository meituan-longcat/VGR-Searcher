"""SerpApi Google Search, Scholar, Images and Lens adapters."""

import requests


def search_request(api_key, engine, **params):
    return requests.get(
        "https://serpapi.com/search.json",
        params={"api_key": api_key, "engine": engine, **params},
        timeout=(10, 120),
        allow_redirects=False,
    )


def result_rows(payload, key):
    if not isinstance(payload, dict):
        raise ValueError("Invalid SerpApi response")
    # SerpApi can report an empty search with an explanatory error on HTTP 200.
    status = (payload.get("search_metadata") or {}).get("status")
    error = payload.get("error")
    if error and "hasn't returned any results" in str(error).lower():
        return []
    if error or status != "Success":
        raise ValueError("SerpApi did not complete the search")
    rows = payload.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Invalid SerpApi results")
    return rows


def image_result(row):
    return {
        "title": row.get("title") or "",
        "url": row.get("link") or "",
        "image_url": row.get("original") or row.get("image") or "",
        "thumbnail_url": row.get("thumbnail") or "",
    }
