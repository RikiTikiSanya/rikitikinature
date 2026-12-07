#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Лента научных статей для Telegram.

Запускается GitHub Actions примерно каждые 10 минут. За один запуск:
  1) обрабатывает нажатия кнопок и сообщения, пришедшие боту;
  2) если пришло время (раз в несколько часов) или вы написали /fetch -
     ищет свежие статьи и новости по вашим темам и присылает карточки.

Только стандартная библиотека Python, ничего устанавливать не нужно.
"""
import datetime as dt
import email.utils
import hashlib
import html
import json
import os
import re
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
UA = "nature-feed-bot/1.0 (personal science feed)"

LANGS = {"ru": "Russian", "uk": "Ukrainian"}


def log(*args):
    print(*args, flush=True)


# --------------------------------------------------------------------------
# Вспомогательное: файлы, время, сеть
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
        # Имя _http_timeout выбрано, чтобы не пересекаться с параметром timeout самого Telegram.
        try:
            res = http_json(self.base + method, params, timeout=_http_timeout)
        except HttpError as e:
            log("[telegram] %s не удался: %s %s" % (method, e.code, e.body[:200]))
            return None
        return res.get("result") if res.get("ok") else None

    def send(self, chat_id, text, **kw):
        return self.call("sendMessage", chat_id=chat_id, text=text[:4000],
                         disable_web_page_preview=True, **kw)


# --------------------------------------------------------------------------
# Gemini (бесплатный ИИ от Google)
# --------------------------------------------------------------------------
class Gemini:
    CANDIDATES = ["gemini-flash-lite-latest", "gemini-2.5-flash-lite",
                  "gemini-2.5-flash", "gemini-flash-latest"]

    def __init__(self, key, state):
        self.key = key
        self.state = state
        self.disabled = False
        self.last_error = ""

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
        if not self.key or self.disabled:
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
                        self.disabled = True
                        self.last_error = "лимит ИИ исчерпан"
                        log("[gemini] лимит исчерпан")
                        return None
                    if e.code in (400, 404) and ("not found" in e.body.lower() or "not supported" in e.body.lower() or e.code == 404):
                        break  # пробуем следующую модель
                    if e.code in (401, 403) or (e.code == 400 and "api key" in e.body.lower()):
                        self.disabled = True
                        self.last_error = "ключ Gemini не принят"
                        log("[gemini] ключ не принят (%s)" % e.code)
                        return None
                    self.last_error = "ошибка ИИ %s" % e.code
                    log("[gemini] ошибка %s %s" % (e.code, e.body[:200]))
                    return None
                cands = res.get("candidates") or []
                if not cands:
                    self.last_error = "пустой ответ ИИ"
                    return None
                parts = (cands[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if text:
                    self.state["gemini_model"] = model
                    return text
                self.last_error = "пустой ответ ИИ"
                return None
        self.last_error = "нет доступной модели Gemini"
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


# --------------------------------------------------------------------------
# Темы, ключевые слова, журналы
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
            "emoji": t.get("emoji", "🔬"),
            "rx": rx,
            "openalex": t.get("openalex", ""),
            "biorxiv": [c.lower() for c in t.get("biorxiv_categories", [])],
            "arxiv": t.get("arxiv", ""),
        })
    return topics


def match_topics(topics, text):
    """Возвращает (список тем, список найденных слов)."""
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
# Источники статей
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
        status["OpenAlex"] = "нет ключа OPENALEX_API_KEY"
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
                    log("[openalex] %s: ошибка %s %s" % (t["name"], e.code, e.body[:150]))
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
    status["OpenAlex"] = ("ошибки запросов: %d" % errors) if errors and not items else "ок (%d работ, %d из белого списка)" % (total, len(items))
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
            status["bioRxiv"] = "ошибка %s" % getattr(e, "code", "json")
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
    status["bioRxiv"] = "ок (%d препринтов просмотрено)" % total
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
            log("[arxiv] ошибка %s" % getattr(e, "code", "xml"))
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
    status["arXiv"] = "ок" if ok else "ошибка"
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
            log("[rss] %s: недоступен (%s)" % (feed["name"], getattr(e, "code", "xml")))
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
    status["Новости (RSS)"] = "%d из %d лент доступны" % (good, len(feeds))
    return items


# --------------------------------------------------------------------------
# Карточки
# --------------------------------------------------------------------------
KIND_LABEL = {"article": "Рецензируемая статья", "review": "Обзор (рецензируемый)",
              "preprint": "Препринт (не рецензирован)", "news": "Новость / пресс-релиз"}
EVIDENCE_LABEL = {"high": "высокая 🟢", "moderate": "средняя 🟡", "low": "низкая 🔴"}

ENRICH_SYSTEM = ("You are a careful science editor. Use ONLY the title and text provided. "
                 "Never invent facts, numbers or conclusions that are not in the text. "
                 "If information is missing, say so plainly. Write in English.")


def enrich(gem, item):
    kind = KIND_LABEL.get(item["kind"], "article")
    text = (item.get("abstract") or "")[:3000]
    prompt = (
        "Kind of item: %s\nTitle: %s\nSource: %s\nText: %s\n\n"
        "Return a JSON object with these keys:\n"
        '"summary": 2-3 plain sentences: what this is about and the main finding (no hype).\n'
        '"study_type": a short label, e.g. "field observations", "lab experiment", "genomic analysis", '
        '"modelling / simulation", "systematic review / meta-analysis", "fossil or archaeological description", '
        '"opinion / perspective", "press release (check the original paper)".\n'
        '"evidence": one of "low", "moderate", "high" - how strong the evidence is, judged only from the text '
        "(sample size, method, replication, limitations; preprints and press releases cannot be rated above moderate; "
        "if the text is too short to judge, use low).\n"
        '"evidence_reason": one sentence explaining the rating using only facts from the text, '
        "or say the abstract does not allow assessment."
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


def render_card(item, topic_emoji):
    kind = item["kind"]
    head = "%s <b>%s</b> · %s" % (topic_emoji, esc(" / ".join(item["topics"])), KIND_LABEL.get(kind, ""))
    title = '<b><a href="%s">%s</a></b>' % (html.escape(item["url"], quote=True), esc(item["title"]))
    meta = "<i>%s · %s</i>" % (esc(item["journal"]), esc(item["date"]))
    summary = item.get("summary") or (item.get("abstract") or "")[:450]
    parts = [head, title, meta, "", esc(summary[:900])]
    if item.get("evidence"):
        line = "🔬 %s · Доказательность: %s" % (esc(item.get("study_type", "")), EVIDENCE_LABEL[item["evidence"]])
        parts += ["", line]
        if item.get("evidence_reason"):
            parts.append("<i>%s (оценка ИИ по аннотации)</i>" % esc(item["evidence_reason"][:350]))
    parts.append("")
    if kind == "news":
        parts.append("📰 Это новость: проверяйте исходную статью по ссылке в тексте.")
    elif kind == "preprint":
        parts.append("📄 Препринт ещё не прошёл рецензирование. Полный текст бесплатно: <a href=\"%s\">читать</a>" %
                     html.escape(item.get("oa_url") or item["url"], quote=True))
    elif item.get("open") and item.get("oa_url"):
        parts.append("🔓 Открытый доступ, полный текст: <a href=\"%s\">читать</a>" % html.escape(item["oa_url"], quote=True))
    else:
        parts.append("🔒 Платный доступ: в боте только аннотация.")
    if item.get("doi"):
        parts.append("DOI: <code>%s</code>" % esc(item["doi"]))
    return "\n".join(parts)[:4000]


def keyboard(item, rating=0):
    iid = item["id"]
    rows = [
        [{"text": "👍✓" if rating > 0 else "👍", "callback_data": "like:" + iid},
         {"text": "👎✓" if rating < 0 else "👎", "callback_data": "dis:" + iid}],
        [{"text": "🇷🇺 Перевод", "callback_data": "ru:" + iid},
         {"text": "🇺🇦 Переклад", "callback_data": "uk:" + iid}],
        [{"text": "💬 Обсудить", "callback_data": "chat:" + iid}],
    ]
    if item.get("url", "").startswith("http"):
        rows[2].append({"text": "🔗 Открыть", "url": item["url"]})
    return {"inline_keyboard": rows}


# --------------------------------------------------------------------------
# Предпочтения (оценки 👍/👎)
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
    if value == prev:  # повторное нажатие снимает оценку
        value = 0
    delta = value - prev
    ratings[item["id"]] = value
    for term in item.get("terms", []):
        prefs["kw"][term] = prefs["kw"].get(term, 0) + delta
    for tp in item.get("topics", []):
        prefs["topic"][tp] = round(prefs["topic"].get(tp, 0) + delta * 0.5, 2)
    return value


# --------------------------------------------------------------------------
# Обработка сообщений и кнопок
# --------------------------------------------------------------------------
HELP_TEXT = (
    "Я присылаю свежие научные статьи и новости по вашим темам.\n\n"
    "Под каждой карточкой:\n"
    "👍 / 👎 - оценка (я учусь на ваших оценках)\n"
    "🇷🇺 / 🇺🇦 - перевод на русский / украинский\n"
    "💬 Обсудить - потом ответьте (Reply) на карточку своим вопросом\n\n"
    "Команды:\n"
    "/fetch - проверить новые публикации прямо сейчас\n"
    "/help - эта подсказка\n\n"
    "Бот работает на бесплатном расписании: реакция на кнопки приходит с задержкой в несколько минут."
)


def remember_message(state, msg, item_id):
    if not msg:
        return
    mm = state.setdefault("msgmap", {})
    mm[str(msg["message_id"])] = item_id


def translate_item(gem, item, lang):
    cache = item.setdefault("tr", {})
    if lang in cache:
        return cache[lang]
    body = item["title"] + "\n\n"
    if item.get("summary"):
        body += item["summary"] + "\n\n"
    if item.get("abstract"):
        body += "Abstract: " + item["abstract"][:2500]
    prompt = ("Translate the following scientific text into %s. Keep scientific terms accurate, keep Latin species "
              "names and numbers unchanged, do not add or remove information. Output only the translation, "
              "keeping the same paragraph structure.\n\n%s") % (LANGS[lang], body)
    out = gem.generate(prompt, system="You are a precise scientific translator.", max_tokens=3000, temperature=0.1)
    if out:
        cache[lang] = out
    return out


QA_SYSTEM = ("You are a thoughtful science discussion partner. You only know the article title and abstract given below "
             "plus general scientific knowledge. Answer the user's question briefly (at most about 150 words) in the "
             "language of the question. Clearly separate what the abstract states from general background knowledge. "
             "If the abstract does not say, say so; never invent data, quotes or results. Point out limitations when relevant.")


def answer_question(gem, item, question, previous):
    ctx = "Title: %s\nSource: %s (%s)\nAbstract/summary: %s\n" % (
        item["title"], item["journal"], item["date"], (item.get("abstract") or item.get("summary") or "")[:2500])
    if previous:
        ctx += "\nPrevious bot message the user replies to:\n%s\n" % previous[:1200]
    return gem.generate(ctx + "\nUser question: " + question, system=QA_SYSTEM, max_tokens=1500, temperature=0.3)


def handle_updates(tg, gem, state, items, chat_id):
    handled = 0
    for _ in range(5):
        offset = state.get("tg_offset", 0)
        updates = tg.call("getUpdates", offset=offset, timeout=0, limit=100,
                          allowed_updates=["message", "callback_query"]) or []
        if not updates:
            break
        for u in updates:
            state["tg_offset"] = u["update_id"] + 1
            try:
                if "callback_query" in u:
                    handle_callback(tg, gem, state, items, chat_id, u["callback_query"])
                elif "message" in u:
                    handle_message(tg, gem, state, items, chat_id, u["message"])
            except Exception as e:  # одна ошибка не должна ломать всё остальное
                log("[update] ошибка обработки: %s: %s" % (type(e).__name__, e))
            handled += 1
    return handled


def handle_message(tg, gem, state, items, chat_id, msg):
    text = (msg.get("text") or "").strip()
    from_chat = str((msg.get("chat") or {}).get("id", ""))
    if not text:
        return
    if not chat_id:
        if text.startswith("/start"):
            tg.send(from_chat, "Ваш chat ID: %s\n\nСкопируйте это число и добавьте в GitHub как секрет "
                               "TELEGRAM_CHAT_ID. После этого бот начнёт присылать статьи." % from_chat)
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
        tg.send(chat_id, "Ищу новые публикации, карточки придут в течение пары минут.")
        return
    reply = msg.get("reply_to_message")
    item_id = state.get("msgmap", {}).get(str(reply["message_id"])) if reply else None
    if not item_id or item_id not in items:
        tg.send(chat_id, "Чтобы обсудить статью, нажмите 💬 под карточкой и ответьте (Reply) на неё своим вопросом.")
        return
    if not gem.key:
        tg.send(chat_id, "Обсуждение недоступно: не задан GEMINI_API_KEY.")
        return
    ans = answer_question(gem, items[item_id], text, reply.get("text", ""))
    if not ans:
        tg.send(chat_id, "ИИ сейчас недоступен (%s). Попробуйте позже." % (gem.last_error or "неизвестная ошибка"),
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
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Эта статья уже удалена из кэша.")
        return
    if action in ("like", "dis"):
        val = apply_rating(state, item, 1 if action == "like" else -1)
        tg.call("answerCallbackQuery", callback_query_id=cid,
                text={1: "Записал 👍", -1: "Записал 👎", 0: "Оценка снята"}[val])
        tg.call("editMessageReplyMarkup", chat_id=chat_id, message_id=msg["message_id"],
                reply_markup=keyboard(item, val))
    elif action in ("ru", "uk"):
        tg.call("answerCallbackQuery", callback_query_id=cid, text="Перевожу...")
        if not gem.key:
            tg.send(chat_id, "Перевод недоступен: не задан GEMINI_API_KEY.")
            return
        out = translate_item(gem, item, action)
        if not out:
            tg.send(chat_id, "Не удалось перевести (%s). Попробуйте позже." % (gem.last_error or "ошибка ИИ"),
                    reply_to_message_id=msg["message_id"])
            return
        sent = tg.send(chat_id, out, reply_to_message_id=msg["message_id"])
        remember_message(state, sent, iid)
    elif action == "chat":
        tg.call("answerCallbackQuery", callback_query_id=cid)
        sent = tg.send(chat_id, "Напишите свой вопрос по этой статье, ответив (Reply) на это сообщение. "
                                "Я отвечу, опираясь на аннотацию.", reply_to_message_id=msg["message_id"])
        remember_message(state, sent, iid)
    else:
        tg.call("answerCallbackQuery", callback_query_id=cid)


# --------------------------------------------------------------------------
# Поиск и рассылка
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
    """Чередуем темы, чтобы одна тема не заняла всю подборку; внутри темы - новые первыми."""
    groups = {}
    for c in cands:
        groups.setdefault(c["topics"][0], []).append(c)
    for g in groups.values():
        g.sort(key=lambda x: (x["date"], x["_score"]), reverse=True)
    ordered, i = [], 0
    names = sorted(groups, key=lambda n: groups[n][0]["date"], reverse=True)
    while any(groups.values()):
        for n in names:
            if groups[n]:
                ordered.append(groups[n].pop(0))
    return ordered


def run_fetch(cfg, tg, gem, state, items, chat_id):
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
    log("[fetch] получено кандидатов: %d" % len(raw))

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
            seen[it["id"]] = today.isoformat()  # по вашим оценкам это неинтересно
            continue
        ids.add(it["id"])
        cands.append(it)
    log("[fetch] новых подходящих: %d" % len(cands))

    day = state.setdefault("day", {})
    if day.get("date") != today.isoformat():
        state["day"] = day = {"date": today.isoformat(), "sent": 0}
    quota = max(0, min(int(cfg.get("max_cards_per_run", 10)),
                       int(cfg.get("max_cards_per_day", 20)) - day["sent"]))
    silent = kyiv_quiet(cfg)
    emoji = {t["name"]: t["emoji"] for t in topics}
    sent_count = 0
    for it in interleave(cands):
        if sent_count >= quota:
            break
        enrich(gem, it)
        card = render_card(it, emoji.get(it["topics"][0], "🔬"))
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
        time.sleep(4)  # бережём лимиты бесплатного ИИ и Telegram
    state["last_fetch"] = now_utc().isoformat()
    state["force_fetch"] = False
    log("[fetch] отправлено карточек: %d" % sent_count)

    if state.pop("report_next", False) or not state.get("reported"):
        state["reported"] = True
        lines = ["Отчёт о проверке источников:"]
        for k, v in status.items():
            lines.append("• %s: %s" % (k, v))
        lines.append("Отправлено карточек: %d (новых подходящих было %d)." % (sent_count, len(cands)))
        if not gem.key:
            lines.append("⚠️ Не задан GEMINI_API_KEY: справки, перевод и обсуждение не работают.")
        elif gem.last_error:
            lines.append("⚠️ ИИ: " + gem.last_error)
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


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        log("Не задан секрет TELEGRAM_BOT_TOKEN.")
        return 1
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    cfg = load_json(CONFIG_PATH, None)
    if not cfg:
        log("Не удалось прочитать config.json (проверьте запятые и кавычки).")
        return 1
    state = load_json(STATE_PATH, {})
    items = load_json(ITEMS_PATH, {})
    before = (dumps(state), dumps(items))
    tg = Telegram(token)
    gem = Gemini(os.environ.get("GEMINI_API_KEY", "").strip(), state)
    try:
        handle_updates(tg, gem, state, items, chat_id)
        if chat_id:
            due = True
            last = state.get("last_fetch")
            if last:
                hours = (now_utc() - dt.datetime.fromisoformat(last)).total_seconds() / 3600
                due = hours >= float(cfg.get("fetch_every_hours", 6))
            if due or state.get("force_fetch"):
                run_fetch(cfg, tg, gem, state, items, chat_id)
    finally:
        prune(state, items)
        after = (dumps(state), dumps(items))
        if after != before:
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                f.write(after[0])
            with open(ITEMS_PATH, "w", encoding="utf-8") as f:
                f.write(after[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
