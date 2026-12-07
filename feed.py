#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Стрічка наукових статей для Telegram."""
import datetime as dt
import email.utils
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib

# ==========================================================================
# ВСТАВТЕ СЮДИ ВСІ ДОЗВОЛЕНІ TELEGRAM ID (У ЛАПКАХ ЧЕРЕЗ КОМУ)
# Наприклад: EXTRA_CHAT_IDS = ["123456789", "987654321"]
# Основний ID для авторозсилки можна тримати в секреті TELEGRAM_CHAT_ID
# або теж додати сюди. Усі вказані тут ID зможуть писати боту і тиснути кнопки.
# ==========================================================================
EXTRA_CHAT_IDS = [
    "2084525738",
    "376215826",
]

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "config.json")
STATE_PATH = os.path.join(ROOT, "state.json")
ITEMS_PATH = os.path.join(ROOT, "items.json")

READER_VERSION = "v4"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
BOT_UA = "nature-feed-bot/4.0 (personal science feed)"
AUTHOR = "Науковий дайджест"


def log(*args):
    print(*args, flush=True)


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1)


class HttpError(Exception):
    def __init__(self, code, body=""):
        super().__init__("HTTP %s" % code)
        self.code = code
        self.body = body


def http(url, data=None, headers=None, timeout=45, retries=2, browser_ua=False):
    hdrs = {"User-Agent": UA if browser_ua else BOT_UA}
    if browser_ua:
        hdrs.setdefault("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8")
        hdrs.setdefault("Accept-Language", "en-US,en;q=0.9")
    hdrs.update(headers or {})
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                body = e.read()[:500].decode("utf-8", "replace")
            except Exception:
                body = ""
            last = HttpError(e.code, body)
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise last
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = HttpError(0, str(getattr(e, "reason", e)))
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise last
    raise last


def http_json(url, payload=None, headers=None, timeout=45, retries=2):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    raw = http(url, data=data, headers=hdrs, timeout=timeout, retries=retries)
    return json.loads(raw.decode("utf-8"))


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
class Telegram:
    def __init__(self, token):
        self.base = "https://api.telegram.org/bot%s/" % token

    def call(self, method, _http_timeout=40, **params):
        try:
            res = http_json(self.base + method, params, timeout=_http_timeout)
        except HttpError as e:
            log("[telegram] %s не вдався: %s %s" % (method, e.code, e.body[:200]))
            return None
        except json.JSONDecodeError:
            return None
        return res.get("result") if res.get("ok") else None

    def send(self, chat_id, text, **kw):
        kw.setdefault("disable_web_page_preview", True)
        return self.call("sendMessage", chat_id=chat_id, text=text[:4000], **kw)


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------
class Gemini:
    CANDIDATES = ["gemini-flash-lite-latest", "gemini-2.5-flash-lite",
                  "gemini-2.5-flash", "gemini-flash-latest"]

    def __init__(self, key, state):
        self.key = key
        self.state = state
        self.bad_key = False
        self.cooldown_until = 0.0
        self.last_error = ""

    @property
    def ready(self):
        return bool(self.key) and not self.bad_key and time.time() >= self.cooldown_until

    def models(self):
        out = []
        for m in (os.environ.get("GEMINI_MODEL", "").strip(), self.state.get("gemini_model", "")):
            if m and m not in out:
                out.append(m)
        for m in self.CANDIDATES:
            if m not in out:
                out.append(m)
        return out

    def generate(self, prompt, system=None, max_tokens=2048, temperature=0.2, json_mode=False):
        if not self.ready:
            if self.key and not self.bad_key:
                self.last_error = "ліміт ШІ вичерпано, спробуйте за кілька хвилин"
            return None
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        for model in self.models():
            url = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % model
            for attempt in range(3):
                try:
                    res = http_json(url, body, headers={"x-goog-api-key": self.key}, timeout=75, retries=1)
                except HttpError as e:
                    if e.code == 429 and attempt < 2:
                        time.sleep(8 * (attempt + 1))
                        continue
                    if e.code == 503 and attempt < 2:
                        time.sleep(3 * (attempt + 1))
                        continue
                    if e.code in (429, 503):
                        self.cooldown_until = time.time() + 120
                        self.last_error = "сервер ШІ перевантажено (%s), спробуйте за 1–2 хв" % e.code
                        log("[gemini] тимчасова помилка %s, пауза 2 хв" % e.code)
                        return None
                    if e.code in (400, 404) and ("not found" in e.body.lower() or "not supported" in e.body.lower() or e.code == 404):
                        break
                    if e.code in (401, 403) or (e.code == 400 and "api key" in e.body.lower()):
                        self.bad_key = True
                        self.last_error = "ключ Gemini не прийнято"
                        log("[gemini] ключ не прийнято (%s)" % e.code)
                        return None
                    self.last_error = "помилка ШІ %s" % e.code
                    log("[gemini] помилка %s %s" % (e.code, e.body[:200]))
                    return None
                cands = res.get("candidates") or []
                if not cands:
                    self.last_error = "порожня відповідь ШІ"
                    return None
                parts = (cands[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if text:
                    self.state["gemini_model"] = model
                    return text
                self.last_error = "порожня відповідь ШІ"
                return None
        self.last_error = "немає доступної моделі Gemini"
        return None

    def generate_json(self, prompt, system=None):
        text = self.generate(prompt, system=system, json_mode=True)
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    return None
        return None

    def generate_json_list(self, prompt, system=None, max_tokens=8192):
        text = self.generate(prompt, system=system, max_tokens=max_tokens, temperature=0.1, json_mode=True)
        if not text:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\[.*\]", text, re.S)
            if m:
                try:
                    data = json.loads(m.group(0))
                except json.JSONDecodeError:
                    data = None
            else:
                data = None
        return data if isinstance(data, list) else None


# --------------------------------------------------------------------------
# Теми, ключові слова, журнали
# --------------------------------------------------------------------------
def compile_topics(cfg):
    topics = []
    for name, t in cfg["topics"].items():
        pats = []
        for kw in t.get("keywords", []):
            kw = kw.strip().lower()
            if not kw:
                continue
            if kw.endswith("*"):
                pats.append(re.escape(kw[:-1]) + r"\w*")
            else:
                pats.append(re.escape(kw))
        rx = re.compile(r"\b(?:" + "|".join(pats) + r")\b", re.I) if pats else None
        topics.append({
            "name": name,
            "label": t.get("label", name),
            "emoji": t.get("emoji", "🔬"),
            "rx": rx,
            "openalex": t.get("openalex", ""),
            "biorxiv": [c.lower() for c in t.get("biorxiv_categories", [])],
            "arxiv": t.get("arxiv", ""),
        })
    return topics


def match_topics(topics, text):
    found_topics, terms = [], []
    for t in topics:
        if not t["rx"]:
            continue
        hits = [m.group(0).lower() for m in t["rx"].finditer(text)]
        if hits:
            found_topics.append(t["name"])
            for h in hits:
                if h not in terms:
                    terms.append(h)
    return found_topics, terms[:12]


def norm_name(s):
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = " ".join(s.split())
    if s.startswith("the "):
        s = s[4:]
    return s


class Whitelist:
    def __init__(self, cfg):
        self.exact = {norm_name(x) for x in cfg.get("journals_exact", [])}
        self.prefix = [norm_name(x).strip() + " " for x in cfg.get("journals_prefix", [])]
        self.contains = [norm_name(x) for x in cfg.get("journals_contains", [])]

    def ok(self, name):
        n = norm_name(name)
        if not n:
            return False
        if n in self.exact:
            return True
        if any(n.startswith(p) for p in self.prefix):
            return True
        return any(c in n for c in self.contains)


# --------------------------------------------------------------------------
# Джерела статей
# --------------------------------------------------------------------------
def make_id(item):
    key = (item.get("doi") or item.get("url") or item.get("title") or "").lower().strip()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


def clean_text(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return " ".join(s.split())


def reconstruct_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def fetch_openalex(cfg, topics, whitelist, since, until, key, status, max_pages_override=None):
    items = []
    if not key:
        status["OpenAlex"] = "немає ключа OPENALEX_API_KEY"
        return items
    select = ("id,doi,title,publication_date,type,primary_location,open_access,"
              "abstract_inverted_index,is_retracted,authorships,best_oa_location")
    max_pages = int(max_pages_override if max_pages_override is not None else cfg.get("openalex_max_pages", 4))
    errors, total = 0, 0
    for t in topics:
        q = t["openalex"]
        if not q:
            continue
        base = "from_publication_date:%s,to_publication_date:%s,type:article|review" % (since, until)
        variants = [
            (base + ",primary_location.source.type:journal,title_and_abstract.search:" + q, None),
            (base + ",title_and_abstract.search:" + q, None),
            (base, q),
        ]
        vi = 0
        cursor = "*"
        for _page in range(max_pages):
            data = None
            while vi < len(variants):
                flt, search = variants[vi]
                params = {"filter": flt, "select": select, "per_page": "100",
                          "sort": "publication_date:desc", "cursor": cursor, "api_key": key}
                if search:
                    params["search"] = search
                url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote, safe=":,|")
                try:
                    data = json.loads(http(url, timeout=60).decode("utf-8"))
                    break
                except HttpError as e:
                    if e.code == 400 and vi + 1 < len(variants):
                        vi += 1
                        continue
                    errors += 1
                    log("[openalex] %s: помилка %s %s" % (t["name"], e.code, e.body[:150]))
                    data = None
                    break
            if not data:
                break
            for w in data.get("results", []):
                total += 1
                it = parse_openalex_work(w, whitelist)
                if it:
                    items.append(it)
            cursor = (data.get("meta") or {}).get("next_cursor")
            if not cursor or not data.get("results"):
                break
    status["OpenAlex"] = ("помилки запитів: %d" % errors) if errors and not items else "ок (%d робіт, %d з білого списку)" % (total, len(items))
    return items


def parse_openalex_work(w, whitelist):
    if w.get("is_retracted"):
        return None
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    journal = src.get("display_name") or ""
    if not whitelist.ok(journal):
        return None
    title = clean_text(w.get("title"))
    if not title:
        return None
    doi = (w.get("doi") or "").replace("https://doi.org/", "")
    url = ("https://doi.org/" + doi) if doi else (loc.get("landing_page_url") or w.get("id"))
    oa = w.get("open_access") or {}
    abstract = clean_text(reconstruct_abstract(w.get("abstract_inverted_index")))
    pdf_url = ""
    best_oa = w.get("best_oa_location") or {}
    if isinstance(best_oa, dict) and best_oa.get("pdf_url"):
        pdf_url = best_oa["pdf_url"]
    return {
        "title": title, "abstract": abstract, "journal": journal,
        "date": (w.get("publication_date") or "")[:10], "doi": doi, "url": url,
        "kind": "review" if w.get("type") == "review" else "article",
        "open": bool(oa.get("is_oa")), "oa_url": oa.get("oa_url") or "", "pdf_url": pdf_url,
    }


def fetch_biorxiv(cfg, topics, since, until, status):
    items = []
    wanted = set()
    for t in topics:
        wanted.update(t["biorxiv"])
    cursor, pages, total = 0, 0, 0
    while pages < 25:
        url = "https://api.biorxiv.org/details/biorxiv/%s/%s/%d" % (since, until, cursor)
        try:
            data = json.loads(http(url, timeout=60).decode("utf-8"))
        except (HttpError, json.JSONDecodeError) as e:
            status["bioRxiv"] = "помилка %s" % getattr(e, "code", "json")
            return items
        coll = data.get("collection") or []
        if not coll:
            break
        for r in coll:
            total += 1
            if (r.get("category") or "").lower() not in wanted:
                continue
            doi = r.get("doi", "")
            ver = r.get("version", "1")
            items.append({
                "title": clean_text(r.get("title")), "abstract": clean_text(r.get("abstract")),
                "journal": "bioRxiv (препринт)", "date": (r.get("date") or "")[:10], "doi": doi,
                "url": "https://doi.org/" + doi if doi else "", "kind": "preprint",
                "open": True,
                "oa_url": ("https://www.biorxiv.org/content/%sv%s.full" % (doi, ver)) if doi else "",
                "pdf_url": ("https://www.biorxiv.org/content/%sv%s.full.pdf" % (doi, ver)) if doi else "",
            })
        cursor += len(coll)
        pages += 1
        msgs = data.get("messages") or [{}]
        tot = int(msgs[0].get("total", 0) or 0)
        if cursor >= tot:
            break
    status["bioRxiv"] = "ок (переглянуто препринтів: %d)" % total
    return items


def fetch_arxiv(topics, since, status):
    items = []
    queries = [t["arxiv"] for t in topics if t["arxiv"]]
    ns = {"a": "http://www.w3.org/2005/Atom"}
    ok = True
    for q in queries:
        params = urllib.parse.urlencode({"search_query": q, "sortBy": "submittedDate",
                                         "sortOrder": "descending", "max_results": "40"})
        try:
            root = ET.fromstring(http("https://export.arxiv.org/api/query?" + params, timeout=60))
        except (HttpError, ET.ParseError) as e:
            ok = False
            log("[arxiv] помилка %s" % getattr(e, "code", "xml"))
            continue
        for e in root.findall("a:entry", ns):
            published = (e.findtext("a:published", "", ns) or "")[:10]
            if published < since:
                continue
            link = e.findtext("a:id", "", ns)
            items.append({
                "title": clean_text(e.findtext("a:title", "", ns)),
                "abstract": clean_text(e.findtext("a:summary", "", ns)),
                "journal": "arXiv (препринт)", "date": published, "doi": "",
                "url": link, "kind": "preprint", "open": True,
                "oa_url": link.replace("/abs/", "/pdf/"),
                "pdf_url": link.replace("/abs/", "/pdf/"),
            })
        time.sleep(2)
    status["arXiv"] = "ок" if ok else "помилка"
    return items


def parse_rss_date(s):
    if not s:
        return None
    try:
        d = email.utils.parsedate_to_datetime(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.astimezone(dt.timezone.utc)
    except (TypeError, ValueError):
        pass
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def fetch_news(cfg, since, status):
    items = []
    good = 0
    feeds = cfg.get("feeds", [])
    for feed in feeds:
        try:
            root = ET.fromstring(http(feed["url"], timeout=40, retries=1))
        except (HttpError, ET.ParseError) as e:
            log("[rss] %s: недоступний (%s)" % (feed["name"], getattr(e, "code", "xml")))
            continue
        good += 1
        for it in root.iter("item"):
            d = parse_rss_date(it.findtext("pubDate"))
            date = d.strftime("%Y-%m-%d") if d else ""
            if not date or date < since:
                continue
            link = (it.findtext("link") or "").strip()
            items.append({
                "title": clean_text(it.findtext("title")),
                "abstract": clean_text(it.findtext("description")),
                "journal": feed["name"], "date": date, "doi": "", "url": link,
                "kind": "news", "open": True, "oa_url": link,
            })
    status["Новини (RSS)"] = "доступно стрічок: %d з %d" % (good, len(feeds))
    return items


# --------------------------------------------------------------------------
# Картки + пояснення складних термінів
# --------------------------------------------------------------------------
KIND_LABEL = {"article": "Рецензована стаття", "review": "Огляд (рецензований)",
              "preprint": "Препринт (не рецензований)", "news": "Новина / прес-реліз"}
EVIDENCE_LABEL = {"high": "висока 🟢", "moderate": "середня 🟡", "low": "низька 🔴"}

ENRICH_SYSTEM = ("You are a careful science editor. Use ONLY the title and text provided. "
                 "Never invent facts, numbers or conclusions that are not in the text. "
                 "If information is missing, say so plainly. Write all values in Ukrainian.")


def enrich(gem, item):
    kind = KIND_LABEL.get(item["kind"], "article")
    text = (item.get("abstract") or "")[:3000]
    prompt = (
        "Kind of item: %s\nTitle: %s\nSource: %s\nText: %s\n\n"
        "Return a JSON object with these keys (all values in Ukrainian, except \"evidence\"):\n"
        '"summary": 2-3 plain sentences: what this is about and the main finding (no hype).\n'
        '"study_type": short label in Ukrainian.\n'
        '"evidence": one of "low", "moderate", "high" (English word).\n'
        '"evidence_reason": one concise sentence explaining the evidence rating.\n'
        '"glossary": list of up to 3 objects {"term": "складний термін", "note": "просте пояснення за 1 речення"} '
        "for specialized scientific terms from the title/text (empty list [] if none are complex)."
    ) % (kind, item["title"], item["journal"], text or "(no abstract available)")
    res = gem.generate_json(prompt, system=ENRICH_SYSTEM)
    if isinstance(res, dict) and res.get("summary"):
        ev = str(res.get("evidence", "")).lower()
        item["summary"] = str(res["summary"]).strip()
        item["study_type"] = str(res.get("study_type", "")).strip()
        item["evidence"] = ev if ev in EVIDENCE_LABEL else ""
        item["evidence_reason"] = str(res.get("evidence_reason", "")).strip()
        gloss = res.get("glossary")
        item["glossary"] = [
            {"term": str(g.get("term", "")).strip(), "note": str(g.get("note", "")).strip()}
            for g in (gloss if isinstance(gloss, list) else [])
            if isinstance(g, dict) and g.get("term") and g.get("note")
        ][:3]
    else:
        item["summary"] = ""
        item["study_type"] = ""
        item["evidence"] = ""
        item["evidence_reason"] = ""
        item["glossary"] = []


def esc(s):
    return html.escape(s or "", quote=False)


def render_card(item, topic_emoji, labels=None):
    labels = labels or {}
    kind = item["kind"]
    topic_text = " / ".join(labels.get(t, t) for t in item["topics"])
    head = "%s <b>%s</b> · %s" % (topic_emoji, esc(topic_text), KIND_LABEL.get(kind, ""))
    if item.get("archive_2026"):
        head += " · <i>архів 2026</i>"
    title = '<b><a href="%s">%s</a></b>' % (html.escape(item["url"], quote=True), esc(item["title"]))
    meta = "<i>%s · %s</i>" % (esc(item["journal"]), esc(item["date"]))
    summary = item.get("summary") or (item.get("abstract") or "")[:450]
    parts = [head, title, meta, "", esc(summary[:900])]
    if item.get("evidence"):
        line = "🔬 %s · Доказовість: %s" % (esc(item.get("study_type", "")), EVIDENCE_LABEL[item["evidence"]])
        parts += ["", line]
        if item.get("evidence_reason"):
            parts.append("<i>%s</i>" % esc(item["evidence_reason"][:300]))
    if item.get("glossary"):
        parts.append("")
        parts.append("📌 <b>Складні терміни:</b>")
        for idx, g in enumerate(item["glossary"], 1):
            parts.append("[%d] <b>%s</b> — %s" % (idx, esc(g["term"]), esc(g["note"])))
    parts.append("")
    if kind == "news":
        parts.append("📰 Новина: першоджерело за посиланням у заголовку.")
    elif kind == "preprint":
        parts.append("📄 Препринт (без рецензування): <a href=\"%s\">текст</a>" %
                     html.escape(item.get("oa_url") or item["url"], quote=True))
    elif item.get("open") and item.get("oa_url"):
        parts.append("🔓 Відкритий доступ: <a href=\"%s\">текст</a>" % html.escape(item["oa_url"], quote=True))
    else:
        parts.append("📖 Повний текст / розбір та словник доступні нижче.")
    if item.get("doi"):
        parts.append("DOI: <code>%s</code>" % esc(item["doi"]))
    return "\n".join(parts)[:4000]


def keyboard(item, rating=0):
    iid = item["id"]
    rows = [
        [{"text": "👍✓" if rating > 0 else "👍", "callback_data": "like:" + iid},
         {"text": "👎✓" if rating < 0 else "👎", "callback_data": "dis:" + iid}],
        [{"text": "🇺🇦 Переклад", "callback_data": "uk:" + iid},
         {"text": "💬 Обговорити", "callback_data": "chat:" + iid}],
    ]
    if item.get("kind") != "news":
        rows.append([{"text": "📖 Читати (EN)", "callback_data": "read:" + iid},
                     {"text": "📖 Читати (UA)", "callback_data": "readuk:" + iid}])
    if item.get("url", "").startswith("http"):
        rows.append([{"text": "🔗 Оригінал", "url": item["url"]}])
    return {"inline_keyboard": rows}


def menu_keyboard():
    return {
        "inline_keyboard": [
            [{"text": "📚 Прислати статтю з архіву", "callback_data": "arch:1"}]
        ]
    }


def send_menu(tg, chat_id, text=None):
    return tg.send(chat_id, text or HELP_TEXT, reply_markup=menu_keyboard())


# --------------------------------------------------------------------------
# Уподобання (оцінки 👍/👎)
# --------------------------------------------------------------------------
def score_item(state, item):
    prefs = state.setdefault("prefs", {"kw": {}, "topic": {}})
    s = sum(prefs["kw"].get(t, 0) for t in item.get("terms", []))
    s += sum(prefs["topic"].get(t, 0) for t in item.get("topics", []))
    return s


def apply_rating(state, item, value):
    prefs = state.setdefault("prefs", {"kw": {}, "topic": {}})
    ratings = state.setdefault("ratings", {})
    prev = ratings.get(item["id"], 0)
    if value == prev:
        value = 0
    delta = value - prev
    ratings[item["id"]] = value
    for term in item.get("terms", []):
        prefs["kw"][term] = prefs["kw"].get(term, 0) + delta
    for tp in item.get("topics", []):
        prefs["topic"][tp] = round(prefs["topic"].get(tp, 0) + delta * 0.5, 2)
    return value


# --------------------------------------------------------------------------
# Повний текст (XML, HTML, PDF) і публікація в Telegram / telegra.ph
# --------------------------------------------------------------------------
def _ltag(el):
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _txt(el):
    return " ".join("".join(el.itertext()).split())


def _fix_entity(m):
    name = m.group(1)
    if name in ("amp", "lt", "gt", "quot", "apos"):
        return m.group(0)
    ch = html.unescape(m.group(0))
    return "" if ch == m.group(0) else ch


def jats_to_blocks(raw):
    text = raw.decode("utf-8", "replace")
    text = re.sub(r"<!DOCTYPE[^>\[]*(\[.*?\])?\s*>", "", text, flags=re.S)
    text = re.sub(r"&([A-Za-z][A-Za-z0-9]*);", _fix_entity, text)
    root = ET.fromstring(text.encode("utf-8"))

    blocks = []
    first = lambda name: next((e for e in root.iter() if _ltag(e) == name), None)

    abstract = first("abstract")
    if abstract is not None:
        parts = [_txt(p) for p in abstract.iter() if _ltag(p) == "p"] or [_txt(abstract)]
        parts = [p for p in parts if p]
        if parts:
            blocks.append(("h", "Abstract"))
            blocks += [("p", p) for p in parts]

    def walk(el):
        for ch in el:
            t = _ltag(ch)
            if t == "title":
                s = _txt(ch)
                if s:
                    blocks.append(("h", s))
            elif t == "p":
                s = _txt(ch)
                if len(s) > 1:
                    blocks.append(("p", s))
            elif t in ("sec", "boxed-text"):
                walk(ch)
            elif t == "list":
                for li in ch.iter():
                    if _ltag(li) == "list-item":
                        s = _txt(li)
                        if s:
                            blocks.append(("p", "• " + s))

    body = first("body")
    if body is not None:
        walk(body)
    return blocks


def html_to_blocks(raw):
    txt = raw.decode("utf-8", "replace")
    txt = re.sub(r"<(script|style|nav|header|footer|aside)[^>]*>.*?</\1>", " ", txt, flags=re.S | re.I)
    blocks = []
    for m in re.finditer(r"<(h[1-4]|p)[^>]*>(.*?)</\1>", txt, flags=re.S | re.I):
        tag, inner = m.group(1).lower(), m.group(2)
        cleaned = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", inner)).split())
        if len(cleaned) > 30:
            blocks.append(("h" if tag.startswith("h") else "p", cleaned))
    return blocks


def extract_pdf_text(raw):
    if not raw.startswith(b"%PDF"):
        return ""
    if shutil.which("pdftotext"):
        try:
            p = subprocess.run(["pdftotext", "-", "-"], input=raw, capture_output=True, timeout=25)
            out = p.stdout.decode("utf-8", "replace").strip()
            if len(out) > 800:
                return out
        except Exception:
            pass
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(raw))
        out = "\n\n".join((pg.extract_text() or "") for pg in reader.pages[:25]).strip()
        if len(out) > 800:
            return out
    except Exception:
        pass

    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.S):
        stream = m.group(1)
        data = stream
        try:
            data = zlib.decompress(stream)
        except Exception:
            pass
        for tm in re.finditer(rb"\(([^()\\]{2,200})\)\s*Tj", data):
            s = tm.group(1).decode("latin1", "replace")
            s = re.sub(r"[^\x20-\x7e\u0400-\u04ff]+", " ", s).strip()
            if len(s) > 1:
                chunks.append(s)
    joined = " ".join(chunks)
    return " ".join(joined.split())


def text_to_blocks(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.!?])\s{2,}", text) if len(p.strip()) > 35]
    return [("p", p[:2500]) for p in paras[:120]]


def blocks_chars(blocks):
    return sum(len(t) for _, t in blocks)


def resolve_pdf_urls(item):
    urls = []
    for u in (item.get("pdf_url"), item.get("oa_url"), item.get("url")):
        if u and u not in urls:
            urls.append(u)
    doi = (item.get("doi") or "").strip()
    if doi:
        try:
            oa = json.loads(http("https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi),
                               timeout=20, retries=1).decode("utf-8"))
            best = (oa.get("best_oa_location") or {})
            for cand in (best.get("pdf_url"), best.get("landing_page_url")):
                if cand and cand not in urls:
                    urls.append(cand)
        except Exception:
            pass
    return urls


def fetch_fulltext(item):
    if item.get("kind") == "news":
        return [], "news"
    doi = item.get("doi")

    if doi:
        try:
            q = urllib.parse.urlencode({"query": 'DOI:"%s"' % doi, "format": "json",
                                        "resultType": "lite", "pageSize": "1"})
            res = json.loads(http("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + q,
                                  timeout=25, retries=1).decode("utf-8"))
            r = ((res.get("resultList") or {}).get("result") or [None])[0]
            if r and r.get("isOpenAccess") == "Y":
                pid = r.get("pmcid") or (r.get("id") if r.get("source") == "PPR" else "")
                if pid:
                    raw = http("https://www.ebi.ac.uk/europepmc/webservices/rest/%s/fullTextXML" % pid,
                               timeout=45, retries=1)
                    blocks = jats_to_blocks(raw)
                    if blocks_chars(blocks) > 1500:
                        return blocks, "Europe PMC"
        except Exception as e:
            log("[fulltext] Europe PMC: %s: %s" % (type(e).__name__, e))

    if doi and (item.get("journal") or "").lower().startswith("biorxiv"):
        try:
            data = json.loads(http("https://api.biorxiv.org/details/biorxiv/%s" % doi,
                                   timeout=25, retries=1).decode("utf-8"))
            coll = data.get("collection") or []
            jats = coll[-1].get("jatsxml") if coll else ""
            if jats:
                blocks = jats_to_blocks(http(jats, timeout=45, retries=1))
                if blocks_chars(blocks) > 1500:
                    return blocks, "bioRxiv"
        except Exception as e:
            log("[fulltext] bioRxiv: %s: %s" % (type(e).__name__, e))

    for u in resolve_pdf_urls(item):
        try:
            raw = http(u, timeout=35, retries=1, browser_ua=True)
        except Exception:
            continue
        if raw.startswith(b"%PDF") or u.lower().endswith(".pdf") or "/pdf/" in u.lower():
            pdf_txt = extract_pdf_text(raw)
            blocks = text_to_blocks(pdf_txt)
            if blocks_chars(blocks) > 1000:
                return blocks, "PDF"
        else:
            blocks = html_to_blocks(raw)
            if blocks_chars(blocks) > 1500:
                return blocks, "HTML"

    return [], "unavailable"


def build_expanded_blocks_from_abstract(gem, item):
    base_txt = item.get("abstract") or item.get("summary") or item["title"]
    blocks = [("h", "Анотація"), ("p", base_txt)]
    if not gem.ready:
        return blocks
    prompt = (
        "The full text/PDF of this article was blocked by the publisher's server, so only the title and abstract are available.\n"
        "Using STRICTLY the facts from the title and abstract below (do NOT invent unstated numbers or results), "
        "write a clear structured breakdown in Ukrainian with sections: "
        "'Ключова ідея та контекст', 'Що саме перевіряли / як проводили', 'Основні висновки', 'Що не вказано в анотації'.\n"
        'Return JSON array of objects: [{"heading": "...", "text": "..."}]\n\n'
        "Title: %s\nJournal: %s (%s)\nAbstract: %s"
    ) % (item["title"], item.get("journal", ""), item.get("date", ""), base_txt[:3500])
    secs = gem.generate_json_list(prompt, system="You are a careful science editor. Never invent facts beyond the abstract.", max_tokens=2500)
    if isinstance(secs, list):
        for s in secs:
            if isinstance(s, dict) and s.get("heading") and s.get("text"):
                blocks.append(("h", str(s["heading"]).strip()))
                blocks.append(("p", str(s["text"]).strip()))
    return blocks


def translate_blocks(gem, blocks, limit_chars=32000):
    trimmed = False
    kept, used = [], 0
    for kind, text in blocks:
        if used + len(text) > limit_chars:
            trimmed = True
            break
        kept.append((kind, text))
        used += len(text)

    chunks, cur, size = [], [], 0
    for b in kept:
        if cur and (size + len(b[1]) > 7500 or len(cur) >= 35):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += len(b[1])
    if cur:
        chunks.append(cur)

    out, partial = [], False
    for chunk in chunks:
        texts = [t for _, t in chunk]
        prompt = ("Translate every string in the JSON array below from English into Ukrainian. "
                  "Return a JSON array with exactly %d strings in the same order. Keep scientific terms accurate; "
                  "keep Latin species names, numbers, units and citation marks unchanged.\n\n%s") % (
            len(texts), json.dumps(texts, ensure_ascii=False))
        res = gem.generate_json_list(prompt, system="You are a fast, precise scientific translator.", max_tokens=8192)
        if not res or len(res) != len(texts):
            single_ok = []
            for t in texts:
                one = gem.generate(
                    "Translate this scientific paragraph to Ukrainian. Keep terms, Latin names and numbers accurate:\n\n" + t,
                    system="You are a precise scientific translator.", max_tokens=2048, temperature=0.1)
                if one:
                    single_ok.append(one)
                else:
                    single_ok = None
                    break
            res = single_ok
        if res:
            out += [(k, s) for (k, _), s in zip(chunk, res)]
        else:
            out += chunk
            partial = True
    return out, partial, trimmed


def make_glossary_list(gem, item, blocks):
    sample = " ".join(t for _, t in blocks[:15])[:3200] or (item.get("abstract") or "")[:2000]
    if not sample.strip() or not gem.ready:
        return []
    prompt = (
        "From this scientific text, pick 4-6 difficult or specialized scientific terms/concepts "
        "and explain each simply in 1-2 sentences in Ukrainian (like footnotes at the end of a chapter).\n"
        'Return JSON array: [{"term": "...", "explanation": "..."}]\n\nText:\n' + sample
    )
    notes = gem.generate_json_list(prompt, system="You explain complex science terms clearly in Ukrainian.", max_tokens=2048)
    if not notes:
        return []
    out = []
    for n in notes[:6]:
        if isinstance(n, dict) and n.get("term") and n.get("explanation"):
            out.append((str(n["term"]).strip(), str(n["explanation"]).strip()))
    return out


def make_glossary_nodes(notes_list):
    if not notes_list:
        return []
    nodes = [{"tag": "hr"}, {"tag": "h4", "children": ["Примітки та складні терміни внизу"]}]
    for i, (term, expl) in enumerate(notes_list, 1):
        nodes.append({
            "tag": "p",
            "children": [
                {"tag": "strong", "children": ["[%d] %s: " % (i, term)]},
                expl,
            ],
        })
    return nodes


def node_bytes(node):
    return len(json.dumps(node, ensure_ascii=False).encode("utf-8")) + 1


def build_nodes(intro, blocks, notes_nodes, tail, byte_limit=58000):
    nodes = list(intro)
    fixed_tail = list(notes_nodes) + list(tail)
    used = sum(node_bytes(n) for n in intro) + sum(node_bytes(n) for n in fixed_tail)
    cut = False
    for kind, text in blocks:
        node = {"tag": "h4" if kind == "h" else "p", "children": [text[:12000]]}
        nb = node_bytes(node)
        if used + nb > byte_limit - 400:
            cut = True
            break
        nodes.append(node)
        used += nb
    if cut:
        nodes.append({"tag": "p", "children": [{"tag": "em", "children": [
            "Текст скорочено через ліміт розміру сторінки. Повну версію дивіться в оригіналі."]}]})
    nodes += fixed_tail
    return nodes


def telegraph_create(state, title, nodes):
    token = state.get("telegraph_token")
    try:
        if not token:
            res = http_json("https://api.telegra.ph/createAccount",
                            {"short_name": "NatureFeed", "author_name": AUTHOR}, timeout=25)
            if not res.get("ok"):
                return None
            token = res["result"]["access_token"]
            state["telegraph_token"] = token
        res = http_json("https://api.telegra.ph/createPage",
                        {"access_token": token, "title": title[:250], "author_name": AUTHOR,
                         "content": nodes, "return_content": False}, timeout=45)
    except (HttpError, json.JSONDecodeError) as e:
        log("[telegraph] помилка: %s" % e)
        return None
    if not res.get("ok"):
        return None
    return res["result"]["url"]


def link_node(text, url):
    return {"tag": "a", "attrs": {"href": url}, "children": [text]}


def prepare_reader_content(gem, item, lang):
    blocks, source = fetch_fulltext(item)
    full = bool(blocks)
    note = ""
    if not full:
        if item.get("kind") == "news":
            note = "Це новина: повний текст за посиланням на оригінал."
            blocks = [("h", "Опис"), ("p", item.get("abstract") or item.get("summary") or "Опис недоступний.")]
        else:
            note = "Видавець обмежив пряме завантаження файлу/сторінки з сервера — підготовлено розбір за анотацією (оригінал відкривається за кнопкою «Оригінал»)."
            blocks = build_expanded_blocks_from_abstract(gem, item)

    title = item["title"]
    partial = trimmed = False
    if lang == "uk":
        if not gem.ready:
            return None, "ШІ зараз недоступний (%s). Спробуйте пізніше." % (gem.last_error or "невідома помилка")
        translated, partial, trimmed = translate_blocks(gem, [("title", title)] + blocks)
        if not translated or translated == [("title", title)] + blocks:
            return None, "Не вдалося перекласти (%s). Спробуйте пізніше." % (gem.last_error or "помилка ШІ")
        title = translated[0][1] or title
        blocks = translated[1:]
        blocks = [("h", "Анотація") if (k == "h" and t.strip().lower() == "abstract") else (k, t) for k, t in blocks]

    notes_list = make_glossary_list(gem, item, blocks)
    return {
        "title": title,
        "blocks": blocks,
        "notes": notes_list,
        "source": source,
        "full": full,
        "note": note,
        "partial": partial,
        "trimmed": trimmed,
    }, ""


def send_full_article_in_telegram(tg, state, target_chat_id, item, content, lang):
    header = "<b>%s</b>\n<i>%s · %s</i>" % (
        esc(content["title"][:260]), esc(item.get("journal", "")), esc(item.get("date", "")))
    if content["note"]:
        header += "\n\n<b>%s</b>" % esc(content["note"])
    elif content["full"]:
        header += "\n\n<i>Джерело повного тексту: %s</i>" % esc(content["source"])

    chunks, cur = [], header
    for kind, text in content["blocks"]:
        piece = ("\n\n<b>%s</b>" if kind == "h" else "\n\n%s") % esc(text[:2800])
        if len(cur) + len(piece) > 3600:
            chunks.append(cur)
            cur = piece.lstrip("\n")
        else:
            cur += piece

    if content["notes"]:
        gloss_block = "\n\n📌 <b>Складні терміни внизу:</b>" + "".join(
            "\n[%d] <b>%s</b> — %s" % (i, esc(t), esc(e)) for i, (t, e) in enumerate(content["notes"], 1)
        )
        if len(cur) + len(gloss_block) <= 3800:
            cur += gloss_block
        else:
            chunks.append(cur)
            cur = gloss_block.lstrip("\n")

    if cur:
        chunks.append(cur)

    max_msgs = 8
    extra = max(0, len(chunks) - max_msgs)
    shown = chunks[:max_msgs]
    for idx, ch in enumerate(shown, 1):
        suffix = ""
        if idx == len(shown):
            if extra:
                suffix += "\n\n<i>Ще %d фрагментів у повній сторінці читання або в оригіналі.</i>" % extra
            suffix += "\n<i>Щоб дізнатися значення будь-якого слова, зробіть Reply або введіть @%s слово.</i>" % (
                esc(state.get("bot_username") or "bot"))
        sent = tg.send(target_chat_id, ch + suffix, parse_mode="HTML")
        remember_message(state, sent, item["id"])
        time.sleep(0.7)


def make_reader_page(gem, state, item, lang):
    content, err = prepare_reader_content(gem, item, lang)
    if not content:
        return None, "", err

    notes_nodes = make_glossary_nodes(content["notes"])
    meta = " · ".join(x for x in [item.get("journal", ""), item.get("date", "")] if x)
    intro = [{"tag": "p", "children": [{"tag": "em", "children": [meta]}]}]
    if item.get("doi"):
        intro.append({"tag": "p", "children": ["DOI: ", {"tag": "code", "children": [item["doi"]]}]})
    if lang == "uk":
        msg = "Переклад зроблено ШІ; для цитування звіряйтеся з оригіналом."
        if content["partial"]:
            msg += " Частину фрагментів залишено мовою оригіналу."
        if content["trimmed"]:
            msg += " Текст скорочено через ліміт довжини."
        intro.append({"tag": "p", "children": [{"tag": "em", "children": [msg]}]})
    if content["note"]:
        intro.append({"tag": "p", "children": [{"tag": "strong", "children": [content["note"]]}]})
    elif content["full"]:
        intro.append({"tag": "p", "children": [{"tag": "em", "children": ["Джерело повного тексту: %s." % content["source"]]}]})
    intro.append({"tag": "hr"})

    tail = [{"tag": "hr"}, {"tag": "p", "children": ["Оригінал: ", link_node(item["url"], item["url"])]}]
    nodes = build_nodes(intro, content["blocks"], notes_nodes, tail)
    url = telegraph_create(state, content["title"], nodes)
    if not url:
        return None, content, "Не вдалося опублікувати сторінку для читання. Спробуйте пізніше."
    return url, content, ""


# --------------------------------------------------------------------------
# Обробка повідомлень, кнопок та inline-пояснень слів
# --------------------------------------------------------------------------
HELP_TEXT = (
    "Стрічка наукових статей.\n\n"
    "Під карткою:\n"
    "👍 / 👎 — оцінка\n"
    "🇺🇦 Переклад — швидкий переклад картки/анотації\n"
    "📖 Читати (EN / UA) — повний текст (включно з PDF, якщо відкритий) у Telegram та сторінці читання + терміни внизу\n"
    "💬 Обговорити — запитати, пояснити слово або перевірити розуміння (Reply на картку)\n\n"
    "Підказка зі словами: введіть @назва_бота слово у будь-якому чаті, щоб швидко дізнатися значення.\n"
    "Команди: /fetch, /archive, /help"
)


def remember_message(state, msg, item_id):
    if not msg:
        return
    mm = state.setdefault("msgmap", {})
    mm[str(msg["message_id"])] = item_id


def translate_item(gem, item):
    cache = item.setdefault("tr", {})
    if "uk" in cache:
        return cache["uk"]
    parts = [item["title"]]
    if item.get("summary"):
        parts.append("Коротко: " + item["summary"])
    if item.get("abstract"):
        parts.append("Abstract: " + item["abstract"][:2200])
    if item.get("glossary"):
        g_lines = "\n".join("• %s: %s" % (g["term"], g["note"]) for g in item["glossary"])
        parts.append("Терміни:\n" + g_lines)
    prompt = ("Translate this scientific text into Ukrainian clearly and concisely. "
              "Keep scientific terms accurate, do not change Latin species names or numbers.\n\n" + "\n\n".join(parts))
    out = gem.generate(prompt, system="You are a precise scientific translator.", max_tokens=2048, temperature=0.1)
    if out:
        cache["uk"] = out
    return out


QA_SYSTEM = ("You are a sharp, friendly science tutor and discussion partner. "
             "Answer in Ukrainian. If the user asks what a word or term means, explain it clearly in simple language "
             "and show how it fits this article. If the user summarizes what they understood, "
             "check their understanding: confirm what is right, gently correct any misunderstanding, "
             "and separate what is in the abstract/text from broader background knowledge. Never invent facts.")


def answer_question(gem, item, question, previous):
    ctx = "Title: %s\nSource: %s (%s)\nSummary: %s\nAbstract: %s\n" % (
        item["title"], item["journal"], item["date"],
        (item.get("summary") or "")[:800],
        (item.get("abstract") or "")[:2200])
    if previous:
        ctx += "\nPrevious message:\n%s\n" % previous[:1000]
    return gem.generate(ctx + "\nUser message: " + question, system=QA_SYSTEM, max_tokens=1500, temperature=0.3)


def explain_word_inline(gem, query_text):
    q = (query_text or "").strip()
    if not q:
        return "Введіть слово або термін після @бота", "Напишіть слово або науковий термін, щоб отримати просте пояснення українською."
    if not gem.ready:
        return "ШІ тимчасово недоступний", "Спробуйте за хвилину або зробіть Reply на картку в чаті."
    prompt = (
        "Explain the word or scientific term '%s' simply and clearly in Ukrainian (2-4 short sentences). "
        "Include plain meaning, context of use, and an example if helpful."
    ) % q[:120]
    ans = gem.generate(prompt, system="You explain words and scientific terms clearly in Ukrainian.", max_tokens=500, temperature=0.2)
    if not ans:
        return "Не вдалося пояснити '%s'" % q[:40], "Спробуйте ще раз трохи пізніше."
    return "Значення: %s" % q[:50], ans[:3500]


def handle_inline_query(tg, gem, state, iq):
    qid = iq.get("id")
    query = (iq.get("query") or "").strip()
    if not qid:
        return
    title, body = explain_word_inline(gem, query)
    result = [{
        "type": "article",
        "id": hashlib.md5((query + str(time.time())).encode("utf-8")).hexdigest()[:16],
        "title": title[:120],
        "description": body[:160],
        "input_message_content": {
            "message_text": "<b>%s</b>\n\n%s" % (esc(query or "Термін"), esc(body)),
            "parse_mode": "HTML",
        },
    }]
    tg.call("answerInlineQuery", inline_query_id=qid, results=json.dumps(result, ensure_ascii=False), cache_time=30)


def handle_updates(tg, gem, state, items, allowed_ids, wait=0, cfg=None, saver=None):
    handled = 0
    for round_ in range(5):
        offset = state.get("tg_offset", 0)
        poll = wait if round_ == 0 else 0
        updates = tg.call("getUpdates", _http_timeout=poll + 20, offset=offset, timeout=poll, limit=100,
                          allowed_updates=["message", "callback_query", "inline_query"])
        if updates is None:
            return None if handled == 0 else handled
        if not updates:
            break
        for u in updates:
            state["tg_offset"] = u["update_id"] + 1
            try:
                if "inline_query" in u:
                    handle_inline_query(tg, gem, state, u["inline_query"])
                elif "callback_query" in u:
                    handle_callback(tg, gem, state, items, allowed_ids, u["callback_query"], cfg=cfg, saver=saver)
                elif "message" in u:
                    handle_message(tg, gem, state, items, allowed_ids, u["message"], cfg=cfg, saver=saver)
            except Exception as e:
                log("[update] помилка обробки: %s: %s" % (type(e).__name__, e))
            handled += 1
    return handled


def handle_message(tg, gem, state, items, allowed_ids, msg, cfg=None, saver=None):
    text = (msg.get("text") or "").strip()
    from_chat = str((msg.get("chat") or {}).get("id", ""))
    if not text or not from_chat:
        return
    if not allowed_ids:
        if text.startswith("/start"):
            tg.send(from_chat, "Ваш chat ID: %s\n\nДодайте його у EXTRA_CHAT_IDS в feed.py або у секрет TELEGRAM_CHAT_ID на GitHub." % from_chat)
        return
    if from_chat not in allowed_ids:
        return
    cmd = text.split()[0].split("@")[0].lower()
    if cmd in ("/start", "/help"):
        send_menu(tg, from_chat, HELP_TEXT)
        return
    if cmd == "/fetch":
        state["force_fetch"] = True
        state["report_next"] = True
        state["_report_chat_id"] = from_chat
        tg.send(from_chat, "Шукаю нові публікації...")
        return
    if cmd in ("/archive", "/more2026"):
        if not cfg:
            tg.send(from_chat, "Не вдалося завантажити конфігурацію.", reply_markup=menu_keyboard())
            return
        tg.send(from_chat, "Шукаю статтю з архіву 2026...")
        sent = pull_archive_2026_now(cfg, tg, gem, state, items, from_chat, count=1)
        if saver:
            prune(state, items)
            saver.save()
        if not sent:
            tg.send(from_chat, "Нових підходящих статей в архіві 2026 зараз не знайдено.", reply_markup=menu_keyboard())
        return
    reply = msg.get("reply_to_message")
    item_id = state.get("msgmap", {}).get(str(reply["message_id"])) if reply else None
    if not item_id or item_id not in items:
        if gem.ready and len(text) <= 80:
            _, expl = explain_word_inline(gem, text)
            tg.send(from_chat, expl, reply_to_message_id=msg["message_id"])
            return
        tg.send(from_chat, "Натисніть 💬 під карткою або зробіть Reply на картку зі своїм запитанням, словом чи переказом.")
        return
    if not gem.key:
        tg.send(from_chat, "Не задано GEMINI_API_KEY.")
        return
    ans = answer_question(gem, items[item_id], text, reply.get("text", ""))
    if not ans:
        tg.send(from_chat, "ШІ зараз недоступний (%s). Спробуйте пізніше." % (gem.last_error or "помилка"),
                reply_to_message_id=msg["message_id"])
        return
    sent = tg.send(from_chat, ans, reply_to_message_id=msg["message_id"])
    remember_message(state, sent, item_id)


def handle_callback(tg, gem, state, items, allowed_ids, cb, cfg=None, saver=None):
    msg = cb.get("message") or {}
    from_chat = str((msg.get("chat") or {}).get("id", ""))
    cid = cb.get("id")
    if not allowed_ids or from_chat not in allowed_ids:
        tg.call("answerCallbackQuery", callback_query_id=cid)
        return
    data = cb.get("data", "")
    action, _, iid = data.partition(":")

    if action == "arch":
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Шукаю статтю з архіву 2026...")
        if not cfg:
            tg.send(from_chat, "Не вдалося завантажити конфігурацію.")
            return
        try:
            count = max(1, min(3, int(iid or "1")))
        except ValueError:
            count = 1
        sent = pull_archive_2026_now(cfg, tg, gem, state, items, from_chat, count=count)
        if saver:
            prune(state, items)
            saver.save()
        if not sent:
            tg.send(from_chat, "Нових підходящих статей в архіві 2026 зараз не знайдено.", reply_markup=menu_keyboard())
        return

    item = items.get(iid)
    if not item:
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Картку вже видалено з кешу.")
        return
    reply_to = msg.get("message_id")

    if action in ("like", "dis"):
        val = apply_rating(state, item, 1 if action == "like" else -1)
        tg.call("answerCallbackQuery", callback_query_id=cid,
                text={1: "Записав 👍", -1: "Записав 👎", 0: "Оцінку знято"}[val])
        tg.call("editMessageReplyMarkup", chat_id=from_chat, message_id=msg["message_id"],
                reply_markup=keyboard(item, val))

    elif action in ("uk", "ru"):
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Перекладаю...")
        if not gem.key:
            tg.send(from_chat, "Переклад недоступний: не задано GEMINI_API_KEY.")
            return
        out = translate_item(gem, item)
        if not out:
            tg.send(from_chat, "Не вдалося перекласти (%s). Спробуйте пізніше." % (gem.last_error or "помилка ШІ"),
                    reply_to_message_id=reply_to)
            return
        sent = tg.send(from_chat, out, reply_to_message_id=reply_to)
        remember_message(state, sent, iid)

    elif action in ("read", "readuk"):
        lang = "uk" if action == "readuk" else "en"
        cache_key = "%s_%s" % (lang, READER_VERSION)
        pages = item.setdefault("pages", {})
        cached = pages.get(cache_key)
        tg.call("answerCallbackQuery", callback_query_id=cid,
                text="Відкриваю..." if cached else "Готую повний текст та примітки...")
        if cached:
            url, content, err = cached, None, ""
        else:
            url, content, err = make_reader_page(gem, state, item, lang)
        if not url and not content:
            tg.send(from_chat, err or "Не вдалося підготувати сторінку.", reply_to_message_id=reply_to)
            return
        if url:
            pages[cache_key] = url
        if content:
            send_full_article_in_telegram(tg, state, from_chat, item, content, lang)
        if url:
            label = "українською" if lang == "uk" else "оригіналом"
            sent = tg.send(from_chat, '📖 <a href="%s">Сторінка читання в Telegram (%s)</a>' % (html.escape(url, quote=True), label),
                           parse_mode="HTML", disable_web_page_preview=False, reply_to_message_id=reply_to,
                           reply_markup={"inline_keyboard": [[{"text": "📖 Відкрити сторінку", "url": url}]]})
            remember_message(state, sent, iid)

    elif action == "chat":
        tg.call("answerCallbackQuery", callback_query_id=cid)
        sent = tg.send(
            from_chat,
            "Зробіть Reply на це повідомлення: можна написати незрозуміле слово/термін, поставити запитання або написати «Я зрозумів так: ... — чи правильно я зрозумів?», і я поясню та перевірю.",
            reply_to_message_id=reply_to,
        )
        remember_message(state, sent, iid)
    else:
        tg.call("answerCallbackQuery", callback_query_id=cid)


# --------------------------------------------------------------------------
# Пошук і розсилка (свіжі + архів за 2026 рік)
# --------------------------------------------------------------------------
def kyiv_quiet(cfg):
    hours = cfg.get("quiet_hours_kyiv") or []
    if len(hours) != 2:
        return False
    try:
        from zoneinfo import ZoneInfo
        h = now_utc().astimezone(ZoneInfo("Europe/Kyiv")).hour
    except Exception:
        h = (now_utc().hour + 2) % 24
    start, end = hours
    return (h >= start or h < end) if start > end else (start <= h < end)


def interleave(cands):
    groups = {}
    for c in cands:
        groups.setdefault(c["topics"][0], []).append(c)
    for g in groups.values():
        g.sort(key=lambda x: (x["date"], x["_score"]), reverse=True)
    ordered = []
    names = sorted(groups, key=lambda n: groups[n][0]["date"], reverse=True)
    while any(groups.values()):
        for n in names:
            if groups[n]:
                ordered.append(groups[n].pop(0))
    return ordered


def fetch_due(cfg, state):
    if state.get("force_fetch"):
        return True
    last = state.get("last_fetch")
    if not last:
        return True
    hours = (now_utc() - dt.datetime.fromisoformat(last)).total_seconds() / 3600
    return hours >= float(cfg.get("fetch_every_hours", 3))


def archive_2026_due(cfg, state):
    every = float(cfg.get("archive_2026_every_hours", 3))
    if every <= 0:
        return False
    last_arch = state.get("last_archive_2026")
    if not last_arch:
        return True
    hours = (now_utc() - dt.datetime.fromisoformat(last_arch)).total_seconds() / 3600
    return hours >= every


def send_cards(tg, gem, state, items, chat_id, cands, quota, silent, emoji, labels, between=None):
    sent_count = 0
    seen = state.setdefault("seen", {})
    today_str = now_utc().date().isoformat()
    day = state.setdefault("day", {})
    if day.get("date") != today_str:
        state["day"] = day = {"date": today_str, "sent": 0}
    for it in interleave(cands):
        if sent_count >= quota:
            break
        enrich(gem, it)
        card = render_card(it, emoji.get(it["topics"][0], "🔬"), labels)
        msg = tg.send(chat_id, card, parse_mode="HTML", disable_notification=silent,
                      reply_markup=keyboard(it))
        if not msg:
            continue
        it.pop("_score", None)
        items[it["id"]] = it
        seen[it["id"]] = today_str
        remember_message(state, msg, it["id"])
        sent_count += 1
        day["sent"] += 1
        time.sleep(2)
        if between:
            between()
    return sent_count


def run_archive_2026(cfg, tg, gem, state, items, chat_id, topics, wl, silent, between=None):
    today = now_utc().date()
    since = "2026-01-01"
    until = (today - dt.timedelta(days=int(cfg.get("max_age_days", 10)) + 1)).isoformat()
    if until < since:
        state["last_archive_2026"] = now_utc().isoformat()
        return 0
    arch_status = {}
    raw = fetch_openalex(cfg, topics, wl, since, until, os.environ.get("OPENALEX_API_KEY", "").strip(),
                         arch_status, max_pages_override=2)
    seen = state.setdefault("seen", {})
    cands, ids = [], set()
    for it in raw:
        if not it.get("title") or not it.get("url") or not it.get("date"):
            continue
        if not it["date"].startswith("2026-"):
            continue
        it["id"] = make_id(it)
        if it["id"] in seen or it["id"] in ids:
            continue
        topic_names, terms = match_topics(topics, it["title"] + " " + (it.get("abstract") or ""))
        if not topic_names:
            continue
        it["topics"], it["terms"] = topic_names[:2], terms
        it["_score"] = score_item(state, it)
        if it["_score"] <= cfg.get("skip_score", -3):
            seen[it["id"]] = today.isoformat()
            continue
        it["archive_2026"] = True
        ids.add(it["id"])
        cands.append(it)
    cands.sort(key=lambda x: (x["_score"], x["date"]), reverse=True)
    quota = int(cfg.get("archive_2026_per_run", 3))
    emoji = {t["name"]: t["emoji"] for t in topics}
    labels = {t["name"]: t["label"] for t in topics}
    sent = send_cards(tg, gem, state, items, chat_id, cands[:15], quota, silent, emoji, labels, between=between)
    state["last_archive_2026"] = now_utc().isoformat()
    log("[archive-2026] надіслано карток: %d (кандидатів: %d)" % (sent, len(cands)))
    return sent


def pull_archive_2026_now(cfg, tg, gem, state, items, target_chat_id, count=1, between=None):
    today = now_utc().date()
    since = "2026-01-01"
    until = today.isoformat()
    topics = compile_topics(cfg)
    wl = Whitelist(cfg)
    arch_status = {}
    raw = fetch_openalex(
        cfg, topics, wl, since, until,
        os.environ.get("OPENALEX_API_KEY", "").strip(),
        arch_status, max_pages_override=2,
    )
    seen = state.setdefault("seen", {})
    cands, ids = [], set()
    for it in raw:
        if not it.get("title") or not it.get("url") or not it.get("date"):
            continue
        if not it["date"].startswith("2026-"):
            continue
        it["id"] = make_id(it)
        if it["id"] in seen or it["id"] in ids:
            continue
        topic_names, terms = match_topics(topics, it["title"] + " " + (it.get("abstract") or ""))
        if not topic_names:
            continue
        it["topics"], it["terms"] = topic_names[:2], terms
        it["_score"] = score_item(state, it)
        if it["_score"] <= cfg.get("skip_score", -3):
            seen[it["id"]] = today.isoformat()
            continue
        it["archive_2026"] = True
        ids.add(it["id"])
        cands.append(it)
    cands.sort(key=lambda x: (x["_score"], x["date"]), reverse=True)
    emoji = {t["name"]: t["emoji"] for t in topics}
    labels = {t["name"]: t["label"] for t in topics}
    sent = send_cards(
        tg, gem, state, items, target_chat_id,
        cands[:15], max(1, int(count)), kyiv_quiet(cfg),
        emoji, labels, between=between,
    )
    log("[archive-on-demand] надіслано карток: %d (кандидатів: %d)" % (sent, len(cands)))
    return sent


def run_fetch(cfg, tg, gem, state, items, chat_id, between=None):
    today = now_utc().date()
    last = state.get("last_fetch")
    max_age = int(cfg.get("max_age_days", 10))
    if last:
        hours = (now_utc() - dt.datetime.fromisoformat(last)).total_seconds() / 3600
        window = min(max_age, max(2, int(hours / 24) + 2))
    else:
        window = max_age
    since = (today - dt.timedelta(days=window)).isoformat()
    until = (today + dt.timedelta(days=1)).isoformat()
    news_since = (today - dt.timedelta(days=int(cfg.get("news_max_age_days", 4)))).isoformat()
    oldest_ok = (today - dt.timedelta(days=max_age)).isoformat()

    topics = compile_topics(cfg)
    wl = Whitelist(cfg)
    status = {}
    raw = []
    raw += fetch_openalex(cfg, topics, wl, since, until, os.environ.get("OPENALEX_API_KEY", "").strip(), status)
    raw += fetch_biorxiv(cfg, topics, since, today.isoformat(), status)
    raw += fetch_arxiv(topics, since, status)
    raw += fetch_news(cfg, news_since, status)
    log("[fetch] отримано кандидатів: %d" % len(raw))

    seen = state.setdefault("seen", {})
    cands, ids = [], set()
    for it in raw:
        if not it.get("title") or not it.get("url") or not it.get("date"):
            continue
        if it["date"] > until or it["date"] < (news_since if it["kind"] == "news" else oldest_ok):
            continue
        it["id"] = make_id(it)
        if it["id"] in seen or it["id"] in ids:
            continue
        topic_names, terms = match_topics(topics, it["title"] + " " + (it.get("abstract") or ""))
        if not topic_names:
            continue
        it["topics"], it["terms"] = topic_names[:2], terms
        it["_score"] = score_item(state, it)
        if it["_score"] <= cfg.get("skip_score", -3):
            seen[it["id"]] = today.isoformat()
            continue
        ids.add(it["id"])
        cands.append(it)
    log("[fetch] нових підходящих: %d" % len(cands))

    day = state.setdefault("day", {})
    if day.get("date") != today.isoformat():
        state["day"] = day = {"date": today.isoformat(), "sent": 0}
    quota = max(0, min(int(cfg.get("max_cards_per_run", 10)),
                       int(cfg.get("max_cards_per_day", 30)) - day["sent"]))
    silent = kyiv_quiet(cfg)
    emoji = {t["name"]: t["emoji"] for t in topics}
    labels = {t["name"]: t["label"] for t in topics}
    sent_count = send_cards(tg, gem, state, items, chat_id, cands, quota, silent, emoji, labels, between=between)
    state["last_fetch"] = now_utc().isoformat()
    state["force_fetch"] = False
    log("[fetch] надіслано карток: %d" % sent_count)

    arch_sent = 0
    if archive_2026_due(cfg, state):
        arch_sent = run_archive_2026(cfg, tg, gem, state, items, chat_id, topics, wl, silent, between=between)

    if state.pop("report_next", False) or not state.get("reported"):
        state["reported"] = True
        rep_chat = state.pop("_report_chat_id", None) or chat_id
        lines = ["Звіт про перевірку джерел:"]
        for k, v in status.items():
            lines.append("• %s: %s" % (k, v))
        lines.append("Надіслано свіжих карток: %d (нових підходящих було %d)." % (sent_count, len(cands)))
        if arch_sent:
            lines.append("Додатково надіслано карток за 2026 рік: %d." % arch_sent)
        if not gem.key:
            lines.append("⚠️ Не задано GEMINI_API_KEY.")
        elif gem.last_error:
            lines.append("⚠️ ШІ: " + gem.last_error)
        tg.send(rep_chat, "\n".join(lines))


def prune(state, items):
    today = now_utc().date()
    cut_items = (today - dt.timedelta(days=45)).isoformat()
    for iid in [k for k, v in items.items() if v.get("date", "") < cut_items]:
        items.pop(iid, None)
    cut_seen = (today - dt.timedelta(days=120)).isoformat()
    seen = state.get("seen", {})
    for k in [k for k, v in seen.items() if v < cut_seen]:
        seen.pop(k, None)
    mm = state.get("msgmap", {})
    if len(mm) > 2000:
        for k in list(mm)[:-1500]:
            mm.pop(k, None)
    ratings = state.get("ratings", {})
    for k in [k for k in ratings if k not in items and k not in seen]:
        ratings.pop(k, None)


# --------------------------------------------------------------------------
# Збереження стану
# --------------------------------------------------------------------------
class Saver:
    def __init__(self, state, items):
        self.state = state
        self.items = items
        self.saved = (dumps(state), dumps(items))
        self.last_sync = time.time()
        self.pending_sync = False

    def save(self):
        cur = (dumps(self.state), dumps(self.items))
        if cur != self.saved:
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                f.write(cur[0])
            with open(ITEMS_PATH, "w", encoding="utf-8") as f:
                f.write(cur[1])
            self.saved = cur
            self.pending_sync = True

    def sync(self, force=False):
        if not os.environ.get("GITHUB_ACTIONS") or not self.pending_sync:
            return
        if not force and time.time() - self.last_sync < 300:
            return

        def git(*args):
            return subprocess.run(["git"] + list(args), cwd=ROOT, capture_output=True, text=True)

        git("config", "user.name", "feed-bot")
        git("config", "user.email", "feed-bot@users.noreply.github.com")
        git("add", "state.json", "items.json")
        if git("diff", "--cached", "--quiet").returncode == 0:
            self.pending_sync = False
            return
        git("commit", "-m", "update state")
        for _ in range(3):
            git("pull", "--rebase", "-q")
            if git("push").returncode == 0:
                self.pending_sync = False
                break
            time.sleep(4)
        else:
            log("[git] не вдалося запушити стан, спробую пізніше")
        self.last_sync = time.time()


def build_allowed_ids(main_chat_id):
    allowed = set()
    for raw in [main_chat_id] + list(EXTRA_CHAT_IDS):
        for part in str(raw or "").replace(";", ",").split(","):
            val = part.strip()
            if val:
                allowed.add(val)
    return allowed


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        log("Не задано секрет TELEGRAM_BOT_TOKEN.")
        return 1
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    allowed_ids = build_allowed_ids(chat_id)
    if not chat_id and EXTRA_CHAT_IDS:
        for cand in EXTRA_CHAT_IDS:
            if str(cand).strip():
                chat_id = str(cand).strip()
                break

    cfg = load_json(CONFIG_PATH, None)
    if not cfg:
        log("Не вдалося прочитати config.json.")
        return 1
    state = load_json(STATE_PATH, {})
    items = load_json(ITEMS_PATH, {})
    tg = Telegram(token)
    gem = Gemini(os.environ.get("GEMINI_API_KEY", "").strip(), state)
    saver = Saver(state, items)

    me = tg.call("getMe")
    if isinstance(me, dict) and me.get("username"):
        state["bot_username"] = me["username"]

    try:
        run_minutes = float(os.environ.get("RUN_MINUTES", "1") or "1")
    except ValueError:
        run_minutes = 1.0
    single = run_minutes < 1.5
    deadline = time.time() + run_minutes * 60
    log("Старт. Працюю приблизно %.0f хв." % run_minutes)

    def between():
        handle_updates(tg, gem, state, items, allowed_ids, wait=0, cfg=cfg, saver=saver)

    try:
        while True:
            left = deadline - time.time()
            if left < 10 and not single:
                break
            wait = 0 if single else int(max(0, min(25, left - 8)))
            n = handle_updates(tg, gem, state, items, allowed_ids, wait=wait, cfg=cfg, saver=saver)
            if n is None:
                time.sleep(4)
            if chat_id:
                if fetch_due(cfg, state):
                    cfg = load_json(CONFIG_PATH, None) or cfg
                    run_fetch(cfg, tg, gem, state, items, chat_id, between=between)
                    n = 1
                elif archive_2026_due(cfg, state):
                    cfg = load_json(CONFIG_PATH, None) or cfg
                    topics = compile_topics(cfg)
                    wl = Whitelist(cfg)
                    run_archive_2026(cfg, tg, gem, state, items, chat_id, topics, wl, kyiv_quiet(cfg), between=between)
                    n = 1
            if n:
                prune(state, items)
                saver.save()
            saver.sync()
            if single:
                break
    finally:
        prune(state, items)
        saver.save()
        saver.sync(force=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
