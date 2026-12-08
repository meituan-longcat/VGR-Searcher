"""Normalize tool names, tool arguments, questions, and page text."""

import ast
import json
import re

TOOL_NAME_ALIASES = {
    "search": "Search",
    "websearch": "Search",
    "google": "Search",
    "googlesearch": "Search",
    "web_search": "Search",
    "searchengine": "Search",
    "linkreader": "LinkReader",
    "link_reader": "LinkReader",
    "visit": "LinkReader",
    "browse": "LinkReader",
    "openurl": "LinkReader",
    "read": "LinkReader",
    "visualsearch": "VisualSearch",
    "visual_search": "VisualSearch",
    "imagesearch": "ImageSearch",
    "image_search": "ImageSearch",
    "imageread": "ImageRead",
    "image_read": "ImageRead",
    "readimage": "ImageRead",
    "imagezoomin": "ImageZoomIn",
    "image_zoom_in": "ImageZoomIn",
    "imagezoom": "ImageZoomIn",
    "zoomimage": "ImageZoomIn",
    "cropread": "ImageZoomIn",
    "crop_read": "ImageZoomIn",
    "readregion": "ImageZoomIn",
    "region_read": "ImageZoomIn",
    "imagecrop": "ImageZoomIn",
    "scholarsearch": "ScholarSearch",
    "scholar_search": "ScholarSearch",
}
_ROADMAP_PREFIXES = (
    "Please answer the following question and also provide your problem-solving roadmap. Question: ",
    "Please answer the following question and also provide your problem-solving roadmap. ",
)
_IMAGE_MD_PATTERN = re.compile("!\\[([^\\]]*)\\]\\([^)]*\\s*[\"\\']?[\"\\']?\\s*\\)")


def clean_image_urls(text):
    if not text:
        return text
    return _IMAGE_MD_PATTERN.sub("![](IMG_URL)", text)


def clean_browse_results(api_response, truncation_length=8000):
    if not isinstance(api_response, dict):
        return []
    browse_data = api_response.get("data")
    if not browse_data or not isinstance(browse_data, list):
        return []
    cleaned = []
    for result in browse_data:
        if not isinstance(result, dict):
            continue
        title = result.get("title", "")
        text = result.get("text", "")
        if not title and (not text):
            title = "Request failed"
            text = "Request failed"
        if text and text != "Request failed":
            text = clean_image_urls(text)
        if text and truncation_length and (len(text) > truncation_length):
            text = text[:truncation_length] + "...[CONTENT TRUNCATED]"
        item = {"url": result.get("url", ""), "title": title, "text": text}
        if (
            result.get("error_status") == "HTTP_NOT_FOUND"
            and result.get("http_status") == 404
        ):
            item.update(error_status="HTTP_NOT_FOUND", http_status=404)
        if result.get("error_status") == "NON_TEXT_CONTENT":
            item["error_status"] = "NON_TEXT_CONTENT"
        if item["url"]:
            cleaned.append(item)
    return cleaned


def strip_roadmap(query, keep=False):
    if not query or keep:
        return query
    for prefix in _ROADMAP_PREFIXES:
        query = query.replace(prefix, "")
    return query


def normalize_tool_name(name):
    if not isinstance(name, str):
        return name
    canonical = TOOL_NAME_ALIASES.get(name.strip().lower())
    if canonical and canonical != name:
        return canonical
    return name


_REPAIR_SUFFIXES = ('"}', '"]}', "]}", "}", "}}")
_REPAIR_MAX_LEN = 4000


def repair_tool_arguments(args):
    """Recover a dictionary from malformed tool arguments, or return an empty dictionary."""
    if isinstance(args, dict):
        return args
    if not isinstance(args, str):
        return {}
    s = args.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        (obj, _) = json.JSONDecoder().raw_decode(s)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            return obj
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    if len(s) <= _REPAIR_MAX_LEN:
        for cut in range(len(s), 0, -1):
            head = s[:cut].rstrip().rstrip(",")
            for suffix in _REPAIR_SUFFIXES:
                try:
                    obj = json.loads(head + suffix)
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(obj, dict):
                    return obj
    return {}


def normalize_tool_calls(message):
    if not isinstance(message, dict):
        return []
    tool_calls = message.get("tool_calls") or []
    out = []
    for tc in tool_calls:
        tc_id = tc.get("id", "") if isinstance(tc, dict) else ""
        func = tc.get("function", tc)
        name = func.get("name", "")
        args = func.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = repair_tool_arguments(args)
        out.append({"id": tc_id, "name": name, "arguments": args})
    return out
