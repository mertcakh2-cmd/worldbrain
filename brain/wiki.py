"""Live Wikipedia access through the official MediaWiki API (standard library only)."""
import json
import urllib.parse
import urllib.request

AGENT = "WorldBrain/1.0 (educational open-source project)"


def _get(lang, params):
    params = {**params, "format": "json", "formatversion": "2"}
    url = f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def search(query, lang="en", limit=3):
    data = _get(lang, {"action": "query", "list": "search",
                       "srsearch": query, "srlimit": limit})
    return [hit["title"] for hit in data["query"]["search"]]


def article(title, lang="en"):
    data = _get(lang, {"action": "query", "prop": "extracts", "explaintext": 1,
                       "redirects": 1, "titles": title})
    page = data["query"]["pages"][0]
    url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}"
    return page["title"], page.get("extract", ""), url


def learn(memory, query, lang="en", limit=3):
    added = 0
    for title in search(query, lang, limit):
        name, text, url = article(title, lang)
        added += memory.add(name, text, url)
    return added
