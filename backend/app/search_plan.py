"""Normalize an image search with one text-only Gemini request."""
import asyncio
import json
import re
from collections import OrderedDict
from unicodedata import normalize

import httpx

from .schemas import SearchPlan, TemporalQuery
from .qa_client import gemini_key_rejected
from .query_plan_cache import normalize_query, plan_key
from .understanding import SEARCH_INSTRUCTIONS


PROMPT_VERSION = "castle-search-v14"
VIETNAMESE_MARKS = frozenset("đơưảạấầẩẫậắằẳẵặẻẽẹếềểễệỉịỏọốồổỗộớờởỡợủụứừửữựỷỹỵ")
STRIPE_DIRECTIONS = r"horizontal|vertical|diagonal"
STRIPE_ORIENTATION = re.compile(rf"\b({STRIPE_DIRECTIONS})(?:ly)?\s+(?:stripes|striped)\b", re.I)
ORIENTED_STRIPED = re.compile(rf"\b(?:{STRIPE_DIRECTIONS})(?:ly)?\s+striped\b", re.I)
ORIENTED_GARMENT = re.compile(
    rf"\b(sweater|shirt|jacket|coat|dress|skirt)\s+with\s+(?:{STRIPE_DIRECTIONS})\s+stripes\b", re.I,
)
# The caption, region-phrase and condition rules are shared with QA planning (understanding.py).
INSTRUCTIONS = SEARCH_INSTRUCTIONS
TEMPORAL_INSTRUCTIONS = """
When timing is stated, output temporal and scope the English caption, phrases and conditions to the
requested frame. Put actions occurring in a different frame into context, with direction relative to
the requested frame. For example, 'showing a pineapple, then cuts it; find the showing' gives an after
context describing cutting the pineapple. Spatial 'behind him' / 'đứng sau thầy' is not temporal.
For 'first/last image of an event', describe the visible state in boundary and choose first or last.
Use no temporal fields for historical background, written dates or unstated timing.
time_windows are alternatives, each with inclusive start_minute, end_minute (minutes since midnight),
sigma_minutes and weight. An exact hour:minute is a point with sigma 10 (20 if approximate).
An hour without minutes spans that hour with sigma 30. Both use weight 1.
For broad periods use sigma 60 and weight 0.7: morning 06–11:59, noon 11–13:59, afternoon
13–17:59, evening 18–23:59, early morning 05–08:59 and late evening 20–23:59.
For meals use sigma 60 and weight 0.4: breakfast 06–10:59, lunch 11–14:59, dinner 17–21:59.
'After lunch' describes lunch before the requested frame, with afternoon as a broad time window.
'7 giờ tối' is one window for 19:00–19:59. 'Early morning or late evening' has two windows.
"""


def gemini_temporal_schema():
    # The provider's schema dialect uses uppercase types and optional properties.
    return {
        "type": "OBJECT",
        "properties": {
            "time_windows": {"type": "ARRAY", "items": {
                "type": "OBJECT", "required": ["start_minute", "end_minute", "sigma_minutes", "weight"],
                "properties": {"start_minute": {"type": "INTEGER"}, "end_minute": {"type": "INTEGER"},
                               "sigma_minutes": {"type": "INTEGER"}, "weight": {"type": "NUMBER"}},
            }},
            "context": {"type": "ARRAY", "items": {
                "type": "OBJECT", "required": ["direction", "description_en"],
                "properties": {"direction": {"type": "STRING", "enum": ["before", "after"]},
                               "description_en": {"type": "STRING"}},
            }},
            "boundary": {"type": "OBJECT", "required": ["position", "description_en"],
                         "properties": {"position": {"type": "STRING", "enum": ["first", "last"]},
                                        "description_en": {"type": "STRING"}}},
        },
    }


def plan_text(query):
    """The cache identity of a query: case, punctuation and spacing ignored, so a retyped sentence ('... camera.'
    vs '... camera') reuses the plan already made instead of a fresh translation with other words."""
    return " ".join(re.sub(r"[^\w\s]", " ", normalize("NFC", query).casefold()).split())


class SearchPlanError(Exception):
    pass


PERSON_WORDS = re.compile(r"\b(woman|women|man|men|person|people|girl|boy|child|kid|lady|guy)\b", re.I)
ATTRIBUTE_ONLY = re.compile(
    r"^(?:an?\s+|the\s+)?(?:[\w-]+\s+){0,4}(shirt|t-shirt|top|blouse|sweater|jumper|hoodie|jacket|coat|dress|skirt|"
    r"shorts|pants|trousers|jeans|leggings|apron|hat|cap|glasses|hair|ponytail|beard|scarf|shoes|sneakers)$", re.I)


def bind_person_attributes(plan):
    """Keep clothing and hair with the one person they describe.

    'woman with long hair' + 'white shirt' + 'dark shorts' becomes one phrase, so a white
    shirt worn by someone else cannot satisfy the requirement. With several people the
    owner is ambiguous, so the phrases are left as the planner wrote them.
    """
    details = list(plan.detail_queries_en)
    people = [i for i, phrase in enumerate(details) if PERSON_WORDS.search(phrase)]
    attributes = [i for i, phrase in enumerate(details)
                  if i not in people and ATTRIBUTE_ONLY.match(phrase.strip())]
    if len(people) != 1 or not attributes:
        return plan
    owner = details[people[0]]
    worn = [details[i].strip() for i in attributes]
    joined = " and ".join(worn)
    merged = f"{owner} in {joined}" if not any(w.lower().endswith(("hair", "ponytail", "beard")) for w in worn) \
        else f"{owner} with {joined}"
    kept = [merged if i == people[0] else phrase for i, phrase in enumerate(details) if i not in attributes]
    return plan.model_copy(update={"detail_queries_en": kept})


def compact_region_details(plan):
    # The caption retains direction. Keep it in the region phrases as well
    # when it distinguishes different subjects in the same description.
    description = " ".join([plan.global_query_en, *plan.detail_queries_en])
    if len({value.casefold() for value in STRIPE_ORIENTATION.findall(description)}) > 1:
        return plan
    details = [ORIENTED_STRIPED.sub("striped", ORIENTED_GARMENT.sub(r"striped \1", phrase))
               for phrase in plan.detail_queries_en]
    return plan.model_copy(update={"detail_queries_en": list(dict.fromkeys(details))})


class SearchPlanner:
    def __init__(self, settings, *, transport=None, plan_store=None, provider=None, model=None, base_url=None,
                 api_key=None, temporal=None):
        self.temporal = getattr(settings, "search_temporal_enabled", False) if temporal is None else temporal
        self.provider = (provider or getattr(settings, 'kis_provider', '') or 'gemini').strip().lower()
        if self.provider not in {'gemini', 'ollama', 'openai_compatible'}:
            self.provider = 'gemini'
        gemini_qa = settings.qa_provider == 'gemini'
        override_key = (api_key or '').strip()
        gemini_keys = list(getattr(settings, 'gemini_keys', []))
        qa_primary = settings.qa_api_key.strip() if gemini_qa else ''
        self.key = override_key or settings.search_plan_api_key.strip() or qa_primary or next(iter(gemini_keys), '')
        self.keys = [k for k in dict.fromkeys([override_key, self.key, qa_primary, *gemini_keys]) if k]
        self.rejected_keys: set[int] = set()
        default_model = (settings.qa_ollama_model if self.provider == 'ollama' else settings.search_plan_model).strip()
        self.model = (model or default_model).strip()
        if self.provider == 'gemini':
            self.base_url = (base_url or 'https://generativelanguage.googleapis.com/v1beta').strip().rstrip('/')
            headers = {}
        else:
            fallback_url = settings.qa_ollama_base_url if self.provider == 'ollama' else settings.qa_base_url
            self.base_url = (base_url or fallback_url or 'http://127.0.0.1:11434/v1').strip().rstrip('/')
            headers = {'Content-Type': 'application/json'}
            if override_key or settings.qa_api_key.strip():
                headers['Authorization'] = f"Bearer {override_key or settings.qa_api_key.strip()}"
        self.timeout = settings.search_plan_timeout_s
        self.cache_size = settings.search_plan_cache_size
        self.cache = OrderedDict()
        self.pending = {}
        self.plan_store = plan_store
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            transport=transport,
        )

    async def aclose(self):
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.client.aclose()

    async def plan(self, query, language):
        query = normalize_query(query)
        # Accented Vietnamese already identifies the language. Reuse the same
        # request in explicit Vietnamese and automatic mode.
        if language == "vi" and VIETNAMESE_MARKS.intersection(normalize("NFC", query).casefold()):
            language = "auto"
        if self.temporal:
            try:
                enhanced = await self._cached_plan(query, language, temporal=True)
            except SearchPlanError:
                enhanced = None
            if enhanced is not None and enhanced.temporal:
                return enhanced
        return await self._cached_plan(query, language, temporal=False)

    async def _cached_plan(self, query, language, temporal):
        # Preserve the separator inside a clock time without affecting sentence punctuation.
        key_text = plan_text(re.sub(r"(?<=\d):(?=\d)", "_", query) if temporal else query)
        key = (key_text, language, self.provider, self.model, "castle-search-v15" if temporal else PROMPT_VERSION)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if key not in self.pending:
            self.pending[key] = asyncio.create_task(self._generate(key, query, language, temporal))
        return await asyncio.shield(self.pending[key])

    async def _generate(self, key, query, language, temporal):
        try:
            stored_key = plan_key("kis", key)
            plan = await self.plan_store.get(stored_key, SearchPlan) if self.plan_store else None
            if plan is None:
                if not self.model or (self.provider == 'gemini' and not self.keys) or (self.provider != 'gemini' and not self.base_url):
                    raise SearchPlanError("LLM lập truy vấn chưa được cấu hình. Bạn có thể nhập mô tả tiếng Anh.")
                plan = await self._request_plan(query, language, temporal=temporal)
                if self.plan_store:
                    plan = await self.plan_store.remember(stored_key, plan)
            self.cache[key] = plan
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return plan
        finally:
            self.pending.pop(key, None)

    async def _request_plan(self, query, language, *, temporal=None):
        temporal = self.temporal if temporal is None else temporal
        if self.provider != "gemini":
            return await self._request_plan_openai(query, language, temporal)
        payload = {
            "systemInstruction": {"parts": [{"text": INSTRUCTIONS + (TEMPORAL_INSTRUCTIONS if temporal else "")}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(
                {"query": query, "language": language}, ensure_ascii=False,
            )}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "required": ["global_query_en", "detail_queries_en", "conditions"],
                    "properties": {
                        "global_query_en": {"type": "STRING", "description": "Natural English caption with all stated visual facts."},
                        "detail_queries_en": {
                            "type": "ARRAY", "maxItems": 5,
                            "description": "At most one short appearance phrase per visible subject. Put actions only in the caption.",
                            "items": {"type": "STRING", "description": (
                                "A visible entity with its distinguishing attributes, such as 'woman in a red polka-dot dress' "
                                "or 'open cabinet door'. Preserve a stated clothing pattern in the phrase."
                            )},
                        },
                        "conditions": {
                            "type": "ARRAY", "maxItems": 5,
                            "items": {
                                "type": "OBJECT", "required": ["kind", "subject"],
                                "properties": {
                                    "kind": {"type": "STRING", "enum": [
                                        "absent", "exactly", "at_least", "at_most", "action", "other",
                                        "left_of", "right_of", "above", "below", "near",
                                    ]},
                                    "subject": {"type": "STRING"},
                                    "target": {"type": "STRING"},
                                    "count": {"type": "INTEGER"},
                                },
                            },
                        },
                    },
                },
                "maxOutputTokens": 1024,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        }
        if temporal:
            payload["generationConfig"]["responseSchema"]["properties"]["temporal"] = gemini_temporal_schema()
            payload["generationConfig"]["maxOutputTokens"] = 1600
        try:
            async with asyncio.timeout(self.timeout):
                response = None
                for index, api_key in enumerate(self.keys):
                    if index in self.rejected_keys:
                        continue
                    response = await self.client.post(
                        f"models/{self.model}:generateContent",
                        headers={"x-goog-api-key": api_key}, json=payload, timeout=self.timeout,
                    )
                    if gemini_key_rejected(response):
                        self.rejected_keys.add(index)
                    elif response.status_code not in (429, 500, 502, 503):
                        break
            if response is None:
                raise SearchPlanError("Các API key lập truy vấn đã cấu hình đều bị Gemini từ chối.")
            if response.status_code == 429:
                raise SearchPlanError("Gemini đã hết lượt gọi. Bạn có thể nhập mô tả tiếng Anh.")
            if not response.is_success:
                raise SearchPlanError(f"Gemini trả lỗi HTTP {response.status_code}. Bạn có thể nhập mô tả tiếng Anh.")
            parts = response.json()["candidates"][0]["content"]["parts"]
            plan = SearchPlan.model_validate_json("".join(
                part.get("text", "") for part in parts if not part.get("thought")
            ))
            return bind_person_attributes(compact_region_details(plan))
        except (TimeoutError, httpx.TimeoutException):
            raise SearchPlanError("Gemini phản hồi quá chậm. Bạn có thể nhập mô tả tiếng Anh.") from None
        except httpx.RequestError:
            raise SearchPlanError("Không kết nối được Gemini. Bạn có thể nhập mô tả tiếng Anh.") from None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise SearchPlanError("Gemini trả dữ liệu không hợp lệ. Bạn có thể nhập mô tả tiếng Anh.") from None

    async def _request_plan_openai(self, query, language, temporal):
        schema_hint = (
            'Return ONLY JSON matching {"global_query_en": "...", "detail_queries_en": ["..."], '
            '"conditions": [{"kind": "absent|exactly|at_least|at_most|action|other|left_of|right_of|above|below|near", '
            '"subject": "...", "target": null, "count": null}]}.'
        )
        instructions = INSTRUCTIONS
        if temporal:
            instructions += TEMPORAL_INSTRUCTIONS
            schema_hint += " The optional temporal object follows this schema: " + json.dumps(
                TemporalQuery.model_json_schema())
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": instructions + "\n" + schema_hint},
                {"role": "user", "content": json.dumps({"query": query, "language": language}, ensure_ascii=False)},
            ],
        }
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.post("/chat/completions", json=payload, timeout=self.timeout)
            if not response.is_success:
                raise SearchPlanError(f"LLM trả lỗi HTTP {response.status_code}. Bạn có thể nhập mô tả tiếng Anh.")
            raw = response.json()["choices"][0]["message"]["content"]
            text = raw.strip() if isinstance(raw, str) else json.dumps(raw)
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
                text = re.sub(r"\s*```$", "", text).strip()
            plan = SearchPlan.model_validate_json(text)
            return bind_person_attributes(compact_region_details(plan))
        except (TimeoutError, httpx.TimeoutException):
            raise SearchPlanError("LLM phản hồi quá chậm. Bạn có thể nhập mô tả tiếng Anh.") from None
        except httpx.RequestError:
            raise SearchPlanError("Không kết nối được LLM. Bạn có thể nhập mô tả tiếng Anh.") from None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise SearchPlanError("LLM trả dữ liệu không hợp lệ. Bạn có thể nhập mô tả tiếng Anh.") from None
