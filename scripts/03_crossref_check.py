"""Verify candidate references against Crossref (title, authors, year, venue, DOI)."""
import json
import time
import urllib.parse
import urllib.request

QUERIES = [
    "Optimal dynamic pricing of inventories with stochastic demand over finite horizons",
    "Periodic pricing of seasonal products in retailing",
    "Dynamic pricing and learning: historical origins, current research, and new directions",
    "Dynamic pricing in the presence of inventory considerations: research overview, current practices, and future directions",
    "Optimal pricing of seasonal products in the presence of forward-looking consumers",
    "Analytics for an online retailer: demand estimation and pricing",
    "Coordinating inventory control and pricing strategies with random demand and fixed ordering cost",
]

out = []
for q in QUERIES:
    url = (
        "https://api.crossref.org/works?rows=3&select=DOI,title,author,issued,container-title,type"
        "&query.bibliographic=" + urllib.parse.quote(q) + "&mailto=research@example.org"
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.load(r)
        items = data["message"]["items"]
    except Exception as e:  # noqa: BLE001
        out.append({"query": q, "error": str(e)})
        continue
    rec = {"query": q, "hits": []}
    for it in items:
        auth = it.get("author", [])
        rec["hits"].append({
            "title": (it.get("title") or [""])[0],
            "authors": [f"{a.get('family','')}, {a.get('given','')}" for a in auth][:4],
            "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
            "venue": (it.get("container-title") or [""])[0],
            "doi": it.get("DOI"),
            "type": it.get("type"),
        })
    out.append(rec)
    time.sleep(1.0)

with open("perishable_pricing/data/processed/crossref_check.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for rec in out:
    print("Q:", rec["query"][:60])
    for h in rec.get("hits", [])[:2]:
        print("   ", h["year"], "|", h["title"][:80], "|", h["venue"][:45], "|", h["doi"])
    print()
