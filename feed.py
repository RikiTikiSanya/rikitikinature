#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Стрічка наукових статей для Telegram.

GitHub Actions запускає цей скрипт, і він працює приблизно RUN_MINUTES хвилин
(у workflow - 50). Весь цей час бот "слухає" Telegram (long polling), тому кнопки
спрацьовують за секунди, а не за 10 хвилин. Поки скрипт працює він:
  1) відповідає на натискання кнопок і повідомлення;
  2) раз на кілька годин (або за командою /fetch) шукає свіжі статті й новини
     за вашими темами та надсилає картки;
  3) за кнопкою "Читати" збирає повний текст (якщо він у відкритому доступі),
     публікує його на telegra.ph і надсилає посилання - у Telegram воно
     відкривається як Instant View, тобто стаття читається прямо в застосунку.

Тільки стандартна бібліотека Python, нічого встановлювати не потрібно.
"""
import datetime as dt
import email.utils
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "config.json")
STATE_PATH = os.path.join(ROOT, "state.json")
ITEMS_PATH = os.path.join(ROOT, "items.json")
UA = "nature-feed-bot/2.0 (personal science feed)"

AUTHOR = "Науковий дайджест"


def log(*args):
    print(*args, flush=True)


# --------------------------------------------------------------------------
# Допоміжне: файли, час, мережа
# --------------------------------------------------------------------------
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


def http(url, data=None, headers=None, timeout=45, retries=2):
    hdrs = {"User-Agent": UA}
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
                time.sleep(3 * (attempt + 1))
                continue
            raise last
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = HttpError(0, str(getattr(e, "reason", e)))
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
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
        # Ім'я _http_timeout обране, щоб не плутати з параметром timeout самого Telegram.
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
# Gemini (безкоштовний ШІ від Google)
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
            for attempt in (0, 1):
                try:
                    res = http_json(url, body, headers={"x-goog-api-key": self.key}, timeout=90, retries=1)
                except HttpError as e:
                    if e.code == 429 and attempt == 0:
                        time.sleep(25)
                        continue
                    if e.code == 429:
                        # Не вимикаємо ШІ назавжди: пауза 5 хвилин, потім пробуємо знову.
                        self.cooldown_until = time.time() + 300
                        self.last_error = "ліміт ШІ вичерпано, спробуйте за кілька хвилин"
                        log("[gemini] ліміт вичерпано, пауза 5 хв")
                        return None
                    if e.code in (400, 404) and ("not found" in e.body.lower() or "not supported" in e.body.lower() or e.code == 404):
                        break  # пробуємо наступну модель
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

    def generate_json_list(self, prompt, system=None, max_tokens=8000):
        text = self.generate(prompt, system=system, max_tokens=max_tokens, temperature=0.1, json_mode=True)
        if not text:
            return None
        data = None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\[.*\]", text, re.S)
            if m:
                try:
                    data = json.loads(m.group(0))
                except json.JSONDecodeError:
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
    """Повертає (список тем, список знайдених слів)."""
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
        self.prefix = [norm_name(x) + " " for x in cfg.get("journals_prefix", [])]
        self.prefix = [p.strip() + " " for p in self.prefix]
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


def fetch_openalex(cfg, topics, whitelist, since, until, key, status):
    items = []
    if not key:
        status["OpenAlex"] = "немає ключа OPENALEX_API_KEY"
        return items
    select = ("id,doi,title,publication_date,type,primary_location,open_access,"
              "abstract_inverted_index,is_retracted,authorships")
    max_pages = int(cfg.get("openalex_max_pages", 4))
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
    return {
        "title": title, "abstract": abstract, "journal": journal,
        "date": (w.get("publication_date") or "")[:10], "doi": doi, "url": url,
        "kind": "review" if w.get("type") == "review" else "article",
        "open": bool(oa.get("is_oa")), "oa_url": oa.get("oa_url") or "",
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
            items.append({
                "title": clean_text(r.get("title")), "abstract": clean_text(r.get("abstract")),
                "journal": "bioRxiv (препринт)", "date": (r.get("date") or "")[:10], "doi": doi,
                "url": "https://doi.org/" + doi if doi else "", "kind": "preprint",
                "open": True, "oa_url": ("https://www.biorxiv.org/content/%sv%s.full" % (doi, r.get("version", "1"))) if doi else "",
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
                "url": link, "kind": "preprint", "open": True, "oa_url": link.replace("/abs/", "/pdf/"),
            })
        time.sleep(3)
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
# Картки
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
        '"study_type": a short label, e.g. "польові спостереження", "лабораторний експеримент", "геномний аналіз", '
        '"моделювання / симуляція", "систематичний огляд / метааналіз", "опис викопних або археологічних знахідок", '
        '"думка / погляд", "прес-реліз (перевірте першоджерело)".\n'
        '"evidence": one of "low", "moderate", "high" (English word) - how strong the evidence is, judged only from the text '
        "(sample size, method, replication, limitations; preprints and press releases cannot be rated above moderate; "
        "if the text is too short to judge, use low).\n"
        '"evidence_reason": one sentence explaining the rating using only facts from the text, '
        "or say that the abstract does not allow an assessment."
    ) % (kind, item["title"], item["journal"], text or "(no abstract available)")
    res = gem.generate_json(prompt, system=ENRICH_SYSTEM)
    if isinstance(res, dict) and res.get("summary"):
        ev = str(res.get("evidence", "")).lower()
        item["summary"] = str(res["summary"]).strip()
        item["study_type"] = str(res.get("study_type", "")).strip()
        item["evidence"] = ev if ev in EVIDENCE_LABEL else ""
        item["evidence_reason"] = str(res.get("evidence_reason", "")).strip()
    else:
        item["summary"] = ""
        item["study_type"] = ""
        item["evidence"] = ""
        item["evidence_reason"] = ""


def esc(s):
    return html.escape(s or "", quote=False)


def render_card(item, topic_emoji, labels=None):
    labels = labels or {}
    kind = item["kind"]
    topic_text = " / ".join(labels.get(t, t) for t in item["topics"])
    head = "%s <b>%s</b> · %s" % (topic_emoji, esc(topic_text), KIND_LABEL.get(kind, ""))
    title = '<b><a href="%s">%s</a></b>' % (html.escape(item["url"], quote=True), esc(item["title"]))
    meta = "<i>%s · %s</i>" % (esc(item["journal"]), esc(item["date"]))
    summary = item.get("summary") or (item.get("abstract") or "")[:450]
    parts = [head, title, meta, "", esc(summary[:900])]
    if item.get("evidence"):
        line = "🔬 %s · Доказовість: %s" % (esc(item.get("study_type", "")), EVIDENCE_LABEL[item["evidence"]])
        parts += ["", line]
        if item.get("evidence_reason"):
            parts.append("<i>%s (оцінка ШІ за анотацією)</i>" % esc(item["evidence_reason"][:350]))
    parts.append("")
    if kind == "news":
        parts.append("📰 Це новина: перевіряйте першоджерело за посиланням у заголовку.")
    elif kind == "preprint":
        parts.append("📄 Препринт ще не пройшов рецензування. Повний текст безкоштовно: <a href=\"%s\">читати</a>" %
                     html.escape(item.get("oa_url") or item["url"], quote=True))
    elif item.get("open") and item.get("oa_url"):
        parts.append("🔓 Відкритий доступ, повний текст: <a href=\"%s\">читати</a>" % html.escape(item["oa_url"], quote=True))
    else:
        parts.append("🔒 Платний доступ: у боті лише анотація.")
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
    if value == prev:  # повторне натискання знімає оцінку
        value = 0
    delta = value - prev
    ratings[item["id"]] = value
    for term in item.get("terms", []):
        prefs["kw"][term] = prefs["kw"].get(term, 0) + delta
    for tp in item.get("topics", []):
        prefs["topic"][tp] = round(prefs["topic"].get(tp, 0) + delta * 0.5, 2)
    return value


# --------------------------------------------------------------------------
# Повний текст статті і публікація на telegra.ph (Instant View у Telegram)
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
    """Розбирає JATS XML (формат повних текстів PMC / bioRxiv).

    Повертає (блоки [(kind, text)], чи_вільна_ліцензія). kind: "h" - заголовок, "p" - абзац.
    """
    text = raw.decode("utf-8", "replace")
    text = re.sub(r"<!DOCTYPE[^>\[]*(\[.*?\])?\s*>", "", text, flags=re.S)
    text = re.sub(r"&([A-Za-z][A-Za-z0-9]*);", _fix_entity, text)
    root = ET.fromstring(text.encode("utf-8"))

    free = False
    for el in root.iter():
        if _ltag(el) == "license":
            s = ET.tostring(el, encoding="unicode").lower()
            if "creativecommons.org" in s or "publicdomain" in s or "public domain" in s:
                free = True
                break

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
            # рисунки, таблиці, формули, посилання пропускаємо

    body = first("body")
    if body is not None:
        walk(body)
    return blocks, free


def blocks_chars(blocks):
    return sum(len(t) for _, t in blocks)


def fetch_fulltext(item):
    """Шукає повний текст у відкритому доступі. Повертає (блоки, джерело) або ([], причина)."""
    if item.get("kind") == "news":
        return [], "news"
    doi = item.get("doi")
    if not doi:
        return [], "no_doi"
    # 1) Europe PMC: повні тексти статей у відкритому доступі
    try:
        q = urllib.parse.urlencode({"query": 'DOI:"%s"' % doi, "format": "json",
                                    "resultType": "lite", "pageSize": "1"})
        res = json.loads(http("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + q,
                              timeout=30, retries=1).decode("utf-8"))
        r = ((res.get("resultList") or {}).get("result") or [None])[0]
        if r and r.get("isOpenAccess") == "Y":
            pid = r.get("pmcid") or (r.get("id") if r.get("source") == "PPR" else "")
            if pid:
                raw = http("https://www.ebi.ac.uk/europepmc/webservices/rest/%s/fullTextXML" % pid,
                           timeout=60, retries=1)
                blocks, _ = jats_to_blocks(raw)
                if blocks_chars(blocks) > 2000:
                    return blocks, "Europe PMC"
    except Exception as e:  # будь-яка помилка тут - не причина падати
        log("[fulltext] Europe PMC: %s: %s" % (type(e).__name__, e))
    # 2) bioRxiv: беремо лише роботи з вільною ліцензією Creative Commons
    if (item.get("journal") or "").lower().startswith("biorxiv"):
        try:
            data = json.loads(http("https://api.biorxiv.org/details/biorxiv/%s" % doi,
                                   timeout=30, retries=1).decode("utf-8"))
            coll = data.get("collection") or []
            jats = coll[-1].get("jatsxml") if coll else ""
            if jats:
                blocks, free = jats_to_blocks(http(jats, timeout=60, retries=1))
                if free and blocks_chars(blocks) > 2000:
                    return blocks, "bioRxiv"
        except Exception as e:
            log("[fulltext] bioRxiv: %s: %s" % (type(e).__name__, e))
    return [], "unavailable"


def translate_blocks(gem, blocks, limit_chars=22000):
    """Перекладає блоки українською шматками. Повертає (блоки, чи_частково, чи_скорочено)."""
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
        if cur and (size + len(b[1]) > 4500 or len(cur) >= 40):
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
                  "keep Latin species names, numbers, units and citation marks like [12] unchanged; "
                  "do not add or drop information.\n\n%s") % (len(texts), json.dumps(texts, ensure_ascii=False))
        res = None
        for _attempt in (0, 1):
            res = gem.generate_json_list(prompt, system="You are a precise scientific translator.")
            if res and len(res) == len(texts) and all(isinstance(x, str) for x in res):
                break
            res = None
        if res:
            out += [(k, s) for (k, _), s in zip(chunk, res)]
        else:
            out += chunk
            partial = True
        time.sleep(3)  # бережемо ліміти безкоштовного ШІ
    return out, partial, trimmed


def node_bytes(node):
    return len(json.dumps(node, ensure_ascii=False).encode("utf-8")) + 1


def build_nodes(intro, blocks, tail, byte_limit=58000):
    """Будує вузли Telegraph і вкладається в ліміт розміру сторінки (64 КБ)."""
    nodes = list(intro)
    used = sum(node_bytes(n) for n in intro) + sum(node_bytes(n) for n in tail)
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
    nodes += tail
    return nodes


def telegraph_create(state, title, nodes):
    token = state.get("telegraph_token")
    try:
        if not token:
            res = http_json("https://api.telegra.ph/createAccount",
                            {"short_name": "NatureFeed", "author_name": AUTHOR}, timeout=30)
            if not res.get("ok"):
                log("[telegraph] createAccount: %s" % res)
                return None
            token = res["result"]["access_token"]
            state["telegraph_token"] = token
        res = http_json("https://api.telegra.ph/createPage",
                        {"access_token": token, "title": title[:250], "author_name": AUTHOR,
                         "content": nodes, "return_content": False}, timeout=60)
    except (HttpError, json.JSONDecodeError) as e:
        log("[telegraph] помилка: %s" % e)
        return None
    if not res.get("ok"):
        log("[telegraph] createPage: %s" % res.get("error"))
        return None
    return res["result"]["url"]


def link_node(text, url):
    return {"tag": "a", "attrs": {"href": url}, "children": [text]}


def make_reader_page(gem, state, item, lang):
    """Створює сторінку для читання. Повертає (url, повідомлення_про_помилку)."""
    blocks, source = fetch_fulltext(item)
    full = bool(blocks)
    note = ""
    if not full:
        if item.get("kind") == "news":
            note = "Це новина: у Telegram показано лише короткий опис. Повний текст - за посиланням на оригінал."
        else:
            note = ("Повний текст недоступний у вільному доступі (платний доступ або обмежена ліцензія), "
                    "тому показано лише анотацію.")
        abstract = item.get("abstract") or item.get("summary") or "Анотація недоступна."
        blocks = [("h", "Abstract"), ("p", abstract)]

    title = item["title"]
    partial = trimmed = False
    if lang == "uk":
        if not gem.ready:
            return None, "ШІ зараз недоступний (%s). Спробуйте пізніше." % (gem.last_error or "невідома помилка")
        translated, partial, trimmed = translate_blocks(gem, [("title", title)] + blocks)
        if not translated or translated == [("title", title)] + blocks:
            # жоден шматок не вдалося перекласти
            return None, "Не вдалося перекласти (%s). Спробуйте пізніше." % (gem.last_error or "помилка ШІ")
        title = translated[0][1] or title
        blocks = translated[1:]
        # заголовок "Abstract" -> "Анотація"
        blocks = [("h", "Анотація") if (k == "h" and t.strip().lower() == "abstract") else (k, t) for k, t in blocks]

    meta = " · ".join(x for x in [item.get("journal", ""), item.get("date", "")] if x)
    intro = [{"tag": "p", "children": [{"tag": "em", "children": [meta]}]}]
    if item.get("doi"):
        intro.append({"tag": "p", "children": ["DOI: ", {"tag": "code", "children": [item["doi"]]}]})
    if lang == "uk":
        msg = "Переклад зроблено ШІ й може містити неточності."
        if full:
            msg += " Для цитування користуйтеся оригіналом."
        if partial:
            msg += " Частину тексту не вдалося перекласти: вона залишена мовою оригіналу."
        if trimmed:
            msg += " Переклад скорочено; повний текст - в оригіналі."
        intro.append({"tag": "p", "children": [{"tag": "em", "children": [msg]}]})
    if note:
        intro.append({"tag": "p", "children": [{"tag": "strong", "children": [note]}]})
    elif full:
        intro.append({"tag": "p", "children": [{"tag": "em", "children": ["Джерело тексту: %s (відкритий доступ)." % source]}]})
    intro.append({"tag": "hr"})

    tail = [{"tag": "hr"}, {"tag": "p", "children": ["Оригінал: ", link_node(item["url"], item["url"])]}]
    nodes = build_nodes(intro, blocks, tail)
    url = telegraph_create(state, title, nodes)
    if not url:
        return None, "Не вдалося опублікувати сторінку для читання. Спробуйте пізніше."
    return url, ""


# --------------------------------------------------------------------------
# Обробка повідомлень і кнопок
# --------------------------------------------------------------------------
HELP_TEXT = (
    "Я надсилаю свіжі наукові статті й новини за вашими темами.\n\n"
    "Під кожною карткою:\n"
    "👍 / 👎 - оцінка (я вчуся на ваших оцінках)\n"
    "🇺🇦 Переклад - переклад назви й анотації українською\n"
    "📖 Читати (EN) - повний текст оригіналом прямо в Telegram\n"
    "📖 Читати (UA) - те саме, але з перекладом українською\n"
    "💬 Обговорити - потім дайте відповідь (Reply) на картку зі своїм запитанням\n"
    "🔗 Оригінал - сторінка статті на сайті журналу\n\n"
    "Повний текст доступний лише для статей у відкритому доступі. Для платних статей показується анотація.\n\n"
    "Команди:\n"
    "/fetch - перевірити нові публікації просто зараз\n"
    "/help - ця підказка"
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
    body = item["title"] + "\n\n"
    if item.get("abstract"):
        body += "Abstract: " + item["abstract"][:2500]
    elif item.get("summary"):
        body += item["summary"]
    prompt = ("Translate the following scientific text into Ukrainian. Keep scientific terms accurate, keep Latin species "
              "names and numbers unchanged, do not add or remove information. Output only the translation, "
              "keeping the same paragraph structure.\n\n%s") % body
    out = gem.generate(prompt, system="You are a precise scientific translator.", max_tokens=3000, temperature=0.1)
    if out:
        cache["uk"] = out
    return out


QA_SYSTEM = ("You are a thoughtful science discussion partner. You only know the article title and abstract given below "
             "plus general scientific knowledge. Answer the user's question briefly (at most about 150 words) in Ukrainian. "
             "Clearly separate what the abstract states from general background knowledge. "
             "If the abstract does not say, say so; never invent data, quotes or results. Point out limitations when relevant.")


def answer_question(gem, item, question, previous):
    ctx = "Title: %s\nSource: %s (%s)\nAbstract/summary: %s\n" % (
        item["title"], item["journal"], item["date"], (item.get("abstract") or item.get("summary") or "")[:2500])
    if previous:
        ctx += "\nPrevious bot message the user replies to:\n%s\n" % previous[:1200]
    return gem.generate(ctx + "\nUser question: " + question, system=QA_SYSTEM, max_tokens=1500, temperature=0.3)


def handle_updates(tg, gem, state, items, chat_id, wait=0):
    """Забирає й обробляє оновлення Telegram. wait - скільки секунд "слухати" (long polling).

    Повертає кількість оброблених оновлень або None, якщо Telegram не відповів.
    """
    handled = 0
    for round_ in range(5):
        offset = state.get("tg_offset", 0)
        poll = wait if round_ == 0 else 0
        updates = tg.call("getUpdates", _http_timeout=poll + 20, offset=offset, timeout=poll, limit=100,
                          allowed_updates=["message", "callback_query"])
        if updates is None:
            return None if handled == 0 else handled
        if not updates:
            break
        for u in updates:
            state["tg_offset"] = u["update_id"] + 1
            try:
                if "callback_query" in u:
                    handle_callback(tg, gem, state, items, chat_id, u["callback_query"])
                elif "message" in u:
                    handle_message(tg, gem, state, items, chat_id, u["message"])
            except Exception as e:  # одна помилка не повинна ламати решту
                log("[update] помилка обробки: %s: %s" % (type(e).__name__, e))
            handled += 1
    return handled


def handle_message(tg, gem, state, items, chat_id, msg):
    text = (msg.get("text") or "").strip()
    from_chat = str((msg.get("chat") or {}).get("id", ""))
    if not text:
        return
    if not chat_id:
        if text.startswith("/start"):
            tg.send(from_chat, "Ваш chat ID: %s\n\nСкопіюйте це число й додайте на GitHub як секрет "
                               "TELEGRAM_CHAT_ID. Після цього бот почне надсилати статті." % from_chat)
        return
    if from_chat != chat_id:
        return
    cmd = text.split()[0].split("@")[0].lower()
    if cmd in ("/start", "/help"):
        tg.send(chat_id, HELP_TEXT)
        return
    if cmd == "/fetch":
        state["force_fetch"] = True
        state["report_next"] = True
        tg.send(chat_id, "Шукаю нові публікації, картки прийдуть за кілька хвилин.")
        return
    reply = msg.get("reply_to_message")
    item_id = state.get("msgmap", {}).get(str(reply["message_id"])) if reply else None
    if not item_id or item_id not in items:
        tg.send(chat_id, "Щоб обговорити статтю, натисніть 💬 під карткою й дайте відповідь (Reply) на неї своїм запитанням.")
        return
    if not gem.key:
        tg.send(chat_id, "Обговорення недоступне: не задано GEMINI_API_KEY.")
        return
    ans = answer_question(gem, items[item_id], text, reply.get("text", ""))
    if not ans:
        tg.send(chat_id, "ШІ зараз недоступний (%s). Спробуйте пізніше." % (gem.last_error or "невідома помилка"),
                reply_to_message_id=msg["message_id"])
        return
    sent = tg.send(chat_id, ans, reply_to_message_id=msg["message_id"])
    remember_message(state, sent, item_id)


def handle_callback(tg, gem, state, items, chat_id, cb):
    msg = cb.get("message") or {}
    from_chat = str((msg.get("chat") or {}).get("id", ""))
    cid = cb.get("id")
    if not chat_id or from_chat != chat_id:
        tg.call("answerCallbackQuery", callback_query_id=cid)
        return
    data = cb.get("data", "")
    action, _, iid = data.partition(":")
    item = items.get(iid)
    if not item:
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Цю статтю вже видалено з кешу.")
        return
    reply_to = msg.get("message_id")

    if action in ("like", "dis"):
        val = apply_rating(state, item, 1 if action == "like" else -1)
        tg.call("answerCallbackQuery", callback_query_id=cid,
                text={1: "Записав 👍", -1: "Записав 👎", 0: "Оцінку знято"}[val])
        tg.call("editMessageReplyMarkup", chat_id=chat_id, message_id=msg["message_id"],
                reply_markup=keyboard(item, val))

    elif action in ("uk", "ru"):  # "ru" лишився для старих карток: теж перекладаємо українською
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Перекладаю...")
        if not gem.key:
            tg.send(chat_id, "Переклад недоступний: не задано GEMINI_API_KEY.")
            return
        out = translate_item(gem, item)
        if not out:
            tg.send(chat_id, "Не вдалося перекласти (%s). Спробуйте пізніше." % (gem.last_error or "помилка ШІ"),
                    reply_to_message_id=reply_to)
            return
        sent = tg.send(chat_id, out, reply_to_message_id=reply_to)
        remember_message(state, sent, iid)

    elif action in ("read", "readuk"):
        lang = "uk" if action == "readuk" else "en"
        pages = item.setdefault("pages", {})
        cached = pages.get(lang)
        tg.call("answerCallbackQuery", callback_query_id=cid,
                text="Відкриваю..." if cached else "Готую статтю, це може зайняти до хвилини...")
        url, err = (cached, "") if cached else make_reader_page(gem, state, item, lang)
        if not url:
            tg.send(chat_id, err or "Не вдалося підготувати статтю.", reply_to_message_id=reply_to)
            return
        pages[lang] = url
        label = "українською" if lang == "uk" else "оригіналом"
        sent = tg.send(chat_id, '📖 <a href="%s">Читати в Telegram (%s)</a>' % (html.escape(url, quote=True), label),
                       parse_mode="HTML", disable_web_page_preview=False, reply_to_message_id=reply_to,
                       reply_markup={"inline_keyboard": [[{"text": "📖 Відкрити", "url": url}]]})
        remember_message(state, sent, iid)

    elif action == "chat":
        tg.call("answerCallbackQuery", callback_query_id=cid)
        sent = tg.send(chat_id, "Напишіть своє запитання по цій статті, відповівши (Reply) на це повідомлення. "
                                "Я відповім, спираючись на анотацію.", reply_to_message_id=reply_to)
        remember_message(state, sent, iid)
    else:
        tg.call("answerCallbackQuery", callback_query_id=cid)


# --------------------------------------------------------------------------
# Пошук і розсилка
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
    """Чергуємо теми, щоб одна не зайняла всю добірку; усередині теми - нові першими."""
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
    return hours >= float(cfg.get("fetch_every_hours", 6))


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
            seen[it["id"]] = today.isoformat()  # за вашими оцінками це нецікаво
            continue
        ids.add(it["id"])
        cands.append(it)
    log("[fetch] нових підходящих: %d" % len(cands))

    day = state.setdefault("day", {})
    if day.get("date") != today.isoformat():
        state["day"] = day = {"date": today.isoformat(), "sent": 0}
    quota = max(0, min(int(cfg.get("max_cards_per_run", 10)),
                       int(cfg.get("max_cards_per_day", 20)) - day["sent"]))
    silent = kyiv_quiet(cfg)
    emoji = {t["name"]: t["emoji"] for t in topics}
    labels = {t["name"]: t["label"] for t in topics}
    sent_count = 0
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
        seen[it["id"]] = today.isoformat()
        remember_message(state, msg, it["id"])
        sent_count += 1
        day["sent"] += 1
        time.sleep(4)  # бережемо ліміти безкоштовного ШІ й Telegram
        if between:
            between()  # поки надсилаємо картки, встигаємо відповідати на кнопки
    state["last_fetch"] = now_utc().isoformat()
    state["force_fetch"] = False
    log("[fetch] надіслано карток: %d" % sent_count)

    if state.pop("report_next", False) or not state.get("reported"):
        state["reported"] = True
        lines = ["Звіт про перевірку джерел:"]
        for k, v in status.items():
            lines.append("• %s: %s" % (k, v))
        lines.append("Надіслано карток: %d (нових підходящих було %d)." % (sent_count, len(cands)))
        if not gem.key:
            lines.append("⚠️ Не задано GEMINI_API_KEY: довідки, переклад і обговорення не працюють.")
        elif gem.last_error:
            lines.append("⚠️ ШІ: " + gem.last_error)
        tg.send(chat_id, "\n".join(lines))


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
# Збереження стану (файли + git-коміт під час роботи)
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
        """У GitHub Actions: комітить і пушить state.json та items.json, щоб нічого не втратити."""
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
            time.sleep(5)
        else:
            log("[git] не вдалося запушити стан, спробую пізніше")
        self.last_sync = time.time()


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        log("Не задано секрет TELEGRAM_BOT_TOKEN.")
        return 1
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    cfg = load_json(CONFIG_PATH, None)
    if not cfg:
        log("Не вдалося прочитати config.json (перевірте коми та лапки).")
        return 1
    state = load_json(STATE_PATH, {})
    items = load_json(ITEMS_PATH, {})
    tg = Telegram(token)
    gem = Gemini(os.environ.get("GEMINI_API_KEY", "").strip(), state)
    saver = Saver(state, items)

    try:
        run_minutes = float(os.environ.get("RUN_MINUTES", "1") or "1")
    except ValueError:
        run_minutes = 1.0
    single = run_minutes < 1.5          # ручний запуск: один прохід
    deadline = time.time() + run_minutes * 60
    log("Старт. Працюю приблизно %.0f хв." % run_minutes)

    def between():
        handle_updates(tg, gem, state, items, chat_id, wait=0)

    try:
        while True:
            left = deadline - time.time()
            if left < 10 and not single:
                break
            wait = 0 if single else int(max(0, min(25, left - 8)))
            n = handle_updates(tg, gem, state, items, chat_id, wait=wait)
            if n is None:
                time.sleep(5)
            if chat_id and fetch_due(cfg, state):
                cfg = load_json(CONFIG_PATH, None) or cfg
                run_fetch(cfg, tg, gem, state, items, chat_id, between=between)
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
