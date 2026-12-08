"""Text search, image search, image reading, cropping, and page evidence extraction."""

import base64
import io
import json
import logging
import os
import time
import threading
from cleaning import normalize_tool_name
from image_compat import downloaded_image_problem, ensure_min_image_side
from llm import summarize
from net import FrameworkError, fetch_public
from page_reader import read_page
from search_provider import image_result, result_rows, search_request
from storage_backend import upload_query_image
from error_diagnostics import RetryDiagnostics
from parallel_tools import ordered_parallel_map, SEARCH_QUERY_WORKERS
from prompts import EXTRACTOR_PROMPT
from summary_tokenizer import SummaryTokenizer, truncate_with_estimate
from summary_content import NO_TEXT_MESSAGE, is_binary_content, is_non_text_page
from source_policy import (
    BLOCKED_MESSAGE,
    BLOCKED_TITLE,
    POLICY_VERSION,
    blocked_page_metadata,
    blocked_source_url,
)
from visual_search_fusion import collect_searches

logger = logging.getLogger("search_agent.tools")


class ImageToolResult(list):
    """Image content parts inserted directly into tool messages."""

    pass


def image_bytes_to_jpeg_b64(raw, max_side=2048):
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max_side and max(img.size) > max_side:
            ratio = max_side / max(img.size)
            img = img.resize(
                (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
            )
        img = ensure_min_image_side(img, max_side=max_side)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


SUMMARY_TOKEN_LIMIT = 1024 * 95


class ToolBox:
    def __init__(self, cfg, summary_tokenizer=None):
        self.cfg = cfg
        self.image_map = {}
        self._next_image_index = 0
        self._image_lock = threading.Lock()
        self._invocation_context = threading.local()
        self.summary_tokenizer = summary_tokenizer

    def _search_rows(self, engine, query, key, max_tries):
        if not self.cfg.serpapi_api_key:
            raise FrameworkError("SERPAPI_API_KEY is required for search.")
        diagnostic = RetryDiagnostics(engine)
        for attempt in range(max_tries):
            diagnostic.start()
            try:
                response = search_request(self.cfg.serpapi_api_key, engine, q=query.strip())
                diagnostic.response(response)
                if response.status_code in (400, 401, 403, 429):
                    break
                if response.status_code == 200:
                    return result_rows(response.json(), key)
            except Exception as exc:
                diagnostic.failed(exc)
            if attempt + 1 < max_tries:
                time.sleep(min(2 ** attempt, 8))
        raise FrameworkError(f"{engine} search failed", diagnostics=diagnostic.snapshot())

    def tool_search(self, query, is_scholar=False, top_k=10, max_tries=10):
        engine = "google_scholar" if is_scholar else "google"
        rows = self._search_rows(engine, query, "organic_results", max_tries)
        cleaned = []
        for row in rows:
            url = row.get("link")
            if not url or not row.get("title") or blocked_page_metadata({"url": url}):
                continue
            item = {"name": row["title"], "url": url, "snippet": row.get("snippet") or ""}
            if row.get("date"):
                item["datePublished"] = row["date"]
            cleaned.append(item)
        return cleaned[:top_k]

    def tool_browse(self, urls, truncation_length=8000, max_tries=None):
        pages = []
        budget = self.cfg.browse_max_tries if max_tries is None else max_tries
        for url in ([urls] if isinstance(urls, str) else urls):
            diagnostic = RetryDiagnostics("page_reader")
            for attempt in range(budget):
                diagnostic.start()
                try:
                    page = read_page(url)
                    if truncation_length and page.get("text"):
                        page["text"] = page["text"][:truncation_length]
                    pages.append(page)
                    break
                except Exception as exc:
                    diagnostic.failed(exc)
                if attempt + 1 < budget:
                    time.sleep(min(2 ** attempt, 8))
            else:
                raise FrameworkError("Page reader request budget exhausted",
                                     diagnostics=diagnostic.snapshot())
        return json.dumps(pages, ensure_ascii=False)

    def link_reader(self, url, description):
        """Read a page and extract evidence relevant to the requested goal."""
        return self._browse_with_goal([url], description)

    def _browse_with_goal(self, urls, goal):
        out = []
        start = time.time()
        for u in urls:
            if time.time() - start > 900:
                out.append(
                    {
                        "url": urls,
                        "goal": goal,
                        "browse_result": "The provided webpage content could not be accessed. Please check the URL or file format.",
                    }
                )
                continue
            r = self._visit_one_url(u, goal)
            if isinstance(r, dict):
                r.pop("goal", None)
                if isinstance(r.get("browse_result"), dict):
                    r["browse_result"].pop("rational", None)
            out.append(r)
        return out

    def _visit_one_url(self, url, goal):
        if blocked_source_url(url):
            logger.info(
                "source_policy=%s tool=LinkReader action=block_request", POLICY_VERSION
            )
            return {"url": url, "browse_result": BLOCKED_MESSAGE}
        err = {
            "url": url,
            "goal": goal,
            "browse_result": "The provided webpage content could not be accessed. Please check the URL or file format.",
        }
        try:
            web_content = self.tool_browse([url], truncation_length=None)
            if is_binary_content(web_content):
                return {"url": url, "browse_result": NO_TEXT_MESSAGE}
            if not web_content or web_content.startswith(f"browse {[url]} error after"):
                return err
            pages = json.loads(web_content)
            if any(
                (
                    p.get("error_status") == "NON_TEXT_CONTENT" or is_non_text_page(p)
                    for p in pages
                )
            ):
                return {"url": url, "browse_result": NO_TEXT_MESSAGE}
            if any((p.get("title") == BLOCKED_TITLE for p in pages)):
                logger.info(
                    "source_policy=%s tool=LinkReader action=block_response",
                    POLICY_VERSION,
                )
                return {"url": url, "browse_result": BLOCKED_MESSAGE}
            not_found = next(
                (p for p in pages if p.get("error_status") == "HTTP_ERROR"), None
            )
            if not_found is not None:
                return {"url": url, "browse_result": not_found["text"]}
            web_content = self._truncate_for_summary(web_content)
            raw = self._summarize(web_content, goal)
            return {"url": url, "browse_result": self._parse_summary(raw)}
        except FrameworkError:
            raise
        except Exception:
            return "Page content could not be processed."

    def _truncate_for_summary(self, web_content):
        from summary_tokenizer import truncate_utf8

        web_content = truncate_utf8(web_content, SUMMARY_TOKEN_LIMIT)
        if self.summary_tokenizer is None:
            return truncate_with_estimate(web_content, SUMMARY_TOKEN_LIMIT)
        if isinstance(self.summary_tokenizer, SummaryTokenizer):
            return self.summary_tokenizer.truncate(web_content, SUMMARY_TOKEN_LIMIT)
        ids = self.summary_tokenizer.encode(web_content, add_special_tokens=False)
        if len(ids) > SUMMARY_TOKEN_LIMIT:
            return truncate_utf8(
                self.summary_tokenizer.decode(
                    ids[:SUMMARY_TOKEN_LIMIT], skip_special_tokens=True
                )
                + "...[CONTENT TRUNCATED]",
                SUMMARY_TOKEN_LIMIT,
            )
        return web_content

    @staticmethod
    def _parse_summary(raw):
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text[3:-3].strip()
            if text.startswith("json"):
                text = text[4:].lstrip()
        obj = json.loads(text)
        if not isinstance(obj, dict) or "evidence" not in obj or "summary" not in obj:
            raise ValueError("summary must contain evidence and summary")
        return {"evidence": obj["evidence"], "summary": obj["summary"]}

    def _summarize(self, web_content, goal):
        from summary_tokenizer import SUMMARY_INPUT_BYTE_LIMIT, truncate_utf8

        goal = truncate_utf8(goal, 8192)
        overhead = len(
            EXTRACTOR_PROMPT.format(webpage_content="", goal=goal).encode("utf-8")
        )
        web_content = truncate_utf8(
            web_content, max(0, SUMMARY_INPUT_BYTE_LIMIT - overhead)
        )
        msgs = [
            {
                "role": "system",
                "content": EXTRACTOR_PROMPT.format(
                    webpage_content=web_content, goal=goal
                ),
            }
        ]
        return summarize(msgs, self.cfg, validate=self._parse_summary)

    def image_search(self, query, max_tries=5):
        rows = self._search_rows("google_images", query, "images_results", max_tries)
        return self._add_images_to_map([image_result(row) for row in rows[:5]])

    def _resolve_image_b64(self, reference_id):
        img_data = self.image_map.get(reference_id)
        if not img_data:
            return (None, f"Image ID {reference_id} not found in image_map.")
        base64_str = img_data.get("base64") if isinstance(img_data, dict) else img_data
        if base64_str:
            try:
                raw = base64.b64decode(base64_str)
            except Exception:
                raw = b""
            jpeg_b64 = image_bytes_to_jpeg_b64(raw)
            if jpeg_b64:
                return (jpeg_b64, None)
        if not isinstance(img_data, dict):
            return (None, f"Could not obtain base64 for image {reference_id}")
        candidates = list(
            dict.fromkeys(
                (u for u in (img_data.get("url"), img_data.get("thumbnail_url")) if u)
            )
        )
        if not candidates:
            return (None, f"Image ID {reference_id} has no valid image data.")
        last_err = None
        for u in candidates:
            try:
                resp = fetch_public(u)
                if resp.status_code == 200 and resp.content:
                    problem = downloaded_image_problem(resp.content)
                    if problem:
                        last_err = problem
                        logger.warning(
                            "Image rejected (%s); trying next source", problem
                        )
                        continue
                    jpeg_b64 = image_bytes_to_jpeg_b64(resp.content)
                    if jpeg_b64:
                        return (jpeg_b64, None)
                    last_err = f"Invalid image response ({len(resp.content)} bytes)"
                else:
                    last_err = f"status={resp.status_code}"
            except Exception as e:
                last_err = type(e).__name__
            logger.warning("Image download failed; trying next source")
        return (
            None,
            f"Failed to download image for {reference_id} (tried {len(candidates)} source(s), last: {last_err})",
        )

    def visual_search(
        self, reference_id, region_of_interest=None, thumbnail_size="medium"
    ):
        (base64_str, err) = self._resolve_image_b64(reference_id)
        if err:
            return {"error": err}
        final_b64 = self._crop_roi(base64_str, region_of_interest)
        if not self.cfg.serpapi_api_key:
            raise FrameworkError("SERPAPI_API_KEY is required for VisualSearch.")
        image_url = upload_query_image(final_b64, self.cfg)
        limit = self.cfg.visual_search_max_results
        batch = collect_searches(
            lambda: search_request(self.cfg.serpapi_api_key, "google_lens",
                                   url=image_url, type="visual_matches", no_cache="true"),
            result_limit=limit,
        )
        logger.info(
            "VisualSearch requests=%d valid_responses=%d returned=%d",
            batch.audit["requests"],
            batch.audit["valid_responses"],
            len(batch.images),
        )
        if not batch.images:
            return "No similar images found."
        return self._add_images_to_map(batch.images, max_results=limit)

    def image_read(self, reference_id):
        (base64_str, err) = self._resolve_image_b64(reference_id)
        if err:
            return {"error": err}
        return ImageToolResult(
            [
                {"type": "text", "text": f"Image {reference_id} loaded:"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_str}"},
                },
            ]
        )

    def region_read(self, reference_id, region):
        (base64_str, err) = self._resolve_image_b64(reference_id)
        if err:
            return {"error": err}
        (cropped_b64, crop_err) = self._crop_region_strict(base64_str, region)
        if crop_err:
            return {"error": crop_err}
        return ImageToolResult(
            [
                {
                    "type": "text",
                    "text": f"Cropped region {region} of image {reference_id} loaded:",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{cropped_b64}"},
                },
            ]
        )

    @staticmethod
    def _parse_norm_bbox(region, name="region"):
        try:
            bbox = json.loads(region) if isinstance(region, str) else region
        except Exception:
            return (
                None,
                f"Invalid {name} {region!r}: must be a JSON string array '[min_x, min_y, max_x, max_y]' with 4 floats in 0-1.",
            )
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return (
                None,
                f"{name} must be an array of 4 numbers [min_x, min_y, max_x, max_y] (0-1 normalized), got: {region!r}.",
            )
        try:
            (x0, y0, x1, y1) = (float(v) for v in bbox)
        except Exception:
            return (None, f"{name} values must be numbers, got: {region!r}.")
        (x0, x1) = (max(0.0, min(x0, x1)), min(1.0, max(x0, x1)))
        (y0, y1) = (max(0.0, min(y0, y1)), min(1.0, max(y0, y1)))
        if x1 - x0 < 0.001 or y1 - y0 < 0.001:
            return (
                None,
                f"{name} {region!r} is degenerate (zero width/height after clamping). Provide a box with min < max, e.g. '[0.1, 0.1, 0.6, 0.6]'.",
            )
        return ((x0, y0, x1, y1), None)

    @classmethod
    def _crop_region_strict(cls, base64_str, region):
        (bbox, err) = cls._parse_norm_bbox(region, name="region")
        if err:
            return (None, err)
        (x0, y0, x1, y1) = bbox
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(base64.b64decode(base64_str)))
            (w, h) = img.size
            box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
            cropped = img.crop(box)
            if cropped.mode != "RGB":
                cropped = cropped.convert("RGB")
            cropped = ensure_min_image_side(cropped)
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG")
            return (base64.b64encode(buf.getvalue()).decode("utf-8"), None)
        except Exception:
            return (None, "Could not crop the requested image region.")

    @staticmethod
    def _crop_roi(base64_str, region_of_interest):
        if not region_of_interest:
            return base64_str
        try:
            from PIL import Image

            bbox = json.loads(region_of_interest)
            if len(bbox) != 4:
                return base64_str
            img = Image.open(io.BytesIO(base64.b64decode(base64_str)))
            (w, h) = img.size
            box = (
                int(bbox[0] * w),
                int(bbox[1] * h),
                int(bbox[2] * w),
                int(bbox[3] * h),
            )
            cropped = img.crop(box)
            if cropped.mode in ("RGBA", "P"):
                cropped = cropped.convert("RGB")
            cropped = ensure_min_image_side(cropped)
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            return base64_str

    def _add_images_to_map(self, images, max_results=10):
        cleaned = []
        for img in images:
            raw_url = img.get("image_url", "")
            thumb = img.get("thumbnail_url", "")
            url = None
            if raw_url and raw_url.startswith(("http://", "https://")):
                url = raw_url
            elif thumb and thumb.startswith(("http://", "https://")):
                url = thumb
            image_id = None
            if url:
                image_id = self._register_image(
                    {"url": url, "thumbnail_url": thumb, "base64": ""}
                )
            item = {
                "title": img.get("title"),
                "url": img.get("url"),
                "thumbnail_url": thumb,
                "original_image_url": raw_url,
            }
            if image_id and url:
                item["image_id"] = image_id
                item["image_url"] = url
            cleaned.append(item)
        return cleaned[:max_results]

    def restore_image_map(self, entries):
        with self._image_lock:
            self.image_map.clear()
            self.image_map.update(entries)
            self._next_image_index = 1 + max(
                (int(ref[8:-1]) for ref in entries), default=-1
            )

    def _register_image(self, value):
        order = getattr(self._invocation_context, "order", None)
        if order is not None:
            (condition, completed, index) = order
            with condition:
                condition.wait_for(lambda: all(completed[:index]))
        with self._image_lock:
            index = max(self._next_image_index, len(self.image_map))
            while f"<image: {index}>" in self.image_map:
                index += 1
            image_id = f"<image: {index}>"
            self._next_image_index = index + 1
            self.image_map[image_id] = value
            return image_id

    def invoke_many(self, tool_calls):
        """Run independent calls in parallel while preserving image registration order."""
        (results, pending) = ([], [])

        def flush():
            condition = threading.Condition()
            completed = [False] * len(pending)

            def invoke_indexed(item):
                (index, call) = item
                self._invocation_context.order = (condition, completed, index)
                try:
                    return self.invoke(call)
                finally:
                    self._invocation_context.order = None
                    with condition:
                        completed[index] = True
                        condition.notify_all()

            results.extend(ordered_parallel_map(invoke_indexed, enumerate(pending)))
            pending.clear()

        for call in tool_calls:
            args = call.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, TypeError):
                    args = {}
            ref = (
                args.get("imgidx", args.get("reference_id"))
                if isinstance(args, dict)
                else None
            )
            if pending and isinstance(ref, str) and (ref not in self.image_map):
                flush()
            pending.append(call)
        flush()
        return results

    def invoke(self, tool_call):
        name = normalize_tool_name(tool_call.get("name"))
        if name not in {normalize_tool_name(n) for n in self.cfg.tool_name_list}:
            return "The requested tool is not enabled."
        args = tool_call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                return f"Invalid JSON in arguments for tool '{name}': {args!r}. Arguments must be a valid JSON object."
        if not isinstance(args, dict):
            return f"Arguments for tool '{name}' must be a JSON object, got: {args!r}."
        try:
            if name == "Search":
                query = args.get("query")
                if isinstance(query, str) and query.strip():
                    query = [query]
                if not (query and isinstance(query, list)):
                    return "The 'query' argument for Search must be a non-empty list of strings."
                return ordered_parallel_map(
                    lambda q: {
                        "query": q,
                        "search_result": self.tool_search(q)
                        if isinstance(q, str) and q.strip()
                        else "Invalid Search query: each query must be a non-empty string.",
                    },
                    query,
                    max_workers=SEARCH_QUERY_WORKERS,
                )
            if name == "ScholarSearch":
                return self.tool_search(args["query"], is_scholar=True)
            if name == "ImageSearch":
                return self.image_search(args["query"])
            if name == "VisualSearch":
                return self.visual_search(
                    args["reference_id"],
                    args.get("region_of_interest"),
                    args.get("thumbnail_size", "medium"),
                )
            if name == "ImageRead":
                return self.image_read(args["reference_id"])
            if name == "ImageZoomIn":
                return self.region_read(args["reference_id"], args["region"])
            if name == "LinkReader":
                return self.link_reader(args["url"], args["description"])
        except FrameworkError as exc:
            exc.diagnostics["tool"] = (
                name
                if name
                in {
                    "Search",
                    "ScholarSearch",
                    "ImageSearch",
                    "VisualSearch",
                    "ImageRead",
                    "ImageZoomIn",
                    "LinkReader",
                }
                else "unknown"
            )
            raise
        except KeyError as e:
            return f"Missing required argument {e} for tool '{name}'. Provided arguments: {sorted(args)}."
        return f"The tool '{name}' is not available. Please only call one of these tools: [{', '.join(self.cfg.tool_name_list)}]. Note tool names are case-sensitive."


def load_tool_schemas(tool_name_list):
    path = os.path.join(os.path.dirname(__file__), "tool_schemas.json")
    all_schemas = json.load(open(path, encoding="utf-8"))
    by_name = {t["function"]["name"]: t for t in all_schemas}
    canonical_names = [normalize_tool_name(n) for n in tool_name_list]
    unknown = set(canonical_names) - by_name.keys()
    if unknown:
        raise ValueError("Unknown tool names in TOOL_NAME_LIST")
    return [by_name[n] for n in canonical_names]
