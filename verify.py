#!/usr/bin/env python3
"""Automated quality gate for the generated animated GitHub profile README."""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA = ROOT / "data"
MAX_BYTES = int(2.5 * 1024 * 1024)


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def main() -> None:
    svgs = sorted(ASSETS.glob("*.svg"))
    if not svgs:
        fail("No SVGs found in assets/")

    for svg in svgs:
        size = svg.stat().st_size
        if size >= MAX_BYTES:
            fail(f"{svg.name} exceeds 2.5 MB ({size} bytes)")
        raw = svg.read_text(encoding="utf-8")
        try:
            ET.fromstring(raw)
        except ET.ParseError as exc:
            fail(f"{svg.name} invalid XML: {exc}")
        if "<animate" in raw.lower():
            fail(f"{svg.name} contains SMIL <animate> tag")
        if "<script" in raw.lower():
            fail(f"{svg.name} contains <script> tag")
        if "Lorem ipsum" in raw or "TODO" in raw or "YOUR NAME" in raw:
            fail(f"{svg.name} contains placeholder text")
        # Check for external URLs (allow standard SVG xmlns only)
        urls = re.findall(r"https?://[^\s\"'<>)]+", raw)
        bad_urls = [u for u in urls if u != "http://www.w3.org/2000/svg"]
        if bad_urls:
            fail(f"{svg.name} contains external URL(s): {bad_urls}")
        print(f"OK  {svg.name:20s} {size/1024:7.1f} KB  XML+clean")

    # Hero checks
    hero_raw = (ASSETS / "hero.svg").read_text(encoding="utf-8")
    intro_circles = len(re.findall(r'<circle class="idot"', hero_raw))
    if intro_circles < 3000:
        fail(f"hero.svg has only {intro_circles} intro circles (need >= 3000)")
    name_tspans = re.findall(r'<text[^>]*fill="url\(#nameGrad\)"[^>]*>(.*?)</text>', hero_raw, re.S)
    if not name_tspans:
        fail("Could not find name <text> in hero.svg")
    span_count = len(re.findall(r"<tspan\b", name_tspans[0]))
    if span_count != len("Hargun Singh"):
        fail(f"hero.svg name tspan count {span_count} != {len('Hargun Singh')}")
    print(f"OK  hero.svg checks      intro_circles={intro_circles} name_tspans={span_count}")

    # Data accuracy checks
    user = json.loads((DATA / "user.json").read_text())
    repos = [r for r in json.loads((DATA / "repos.json").read_text()) if not r.get("fork")]
    gql = json.loads((DATA / "graphql.json").read_text())
    total_stars = sum(int(r.get("stargazers_count", 0)) for r in repos)
    total_forks = sum(int(r.get("forks_count", 0)) for r in repos)
    total_contribs = int(
        gql.get("data", {}).get("user", {}).get("contributionsCollection", {}).get("contributionCalendar", {}).get("totalContributions", 0)
    )
    stats_raw = (ASSETS / "stats.svg").read_text(encoding="utf-8")
    about_raw = (ASSETS / "about.svg").read_text(encoding="utf-8")

    ml_path = DATA / "ml_lit_repos.json"
    if ml_path.exists():
        for mr in json.loads(ml_path.read_text()):
            if not mr.get("fork") and mr["name"] not in about_raw:
                fail(f"about.svg missing ML-LIT repo {mr['full_name']}")
    personal_sorted = sorted(
        [r for r in repos if r["name"] != user["login"]],
        key=lambda r: (int(r.get("stargazers_count", 0)), r.get("pushed_at", "")),
        reverse=True,
    )
    for r in personal_sorted[:4]:
        if r["name"] not in about_raw:
            fail(f"about.svg missing repo {r['name']}")
    for expected in (str(total_stars), str(total_forks), str(user["followers"]), str(total_contribs), str(len(repos))):
        if f">{expected}</text>" not in stats_raw:
            fail(f"stats.svg missing exact stat value {expected}")
    print(
        f"OK  data accuracy        stars={total_stars} forks={total_forks} "
        f"followers={user['followers']} contribs={total_contribs} repos={len(repos)}"
    )

    lc_path = DATA / "leetcode.json"
    if lc_path.exists():
        lc_raw = json.loads(lc_path.read_text(encoding="utf-8"))
        lc_ac = (lc_raw.get("matchedUser") or {}).get("submitStats", {}).get("acSubmissionNum", [])
        lc_total = next((int(x["count"]) for x in lc_ac if x["difficulty"] == "All"), 0)
        lc_svg = (ASSETS / "leetcode.svg").read_text(encoding="utf-8")
        if f">{lc_total}</text>" not in lc_svg:
            fail(f"leetcode.svg missing exact solved count {lc_total}")
        print(f"OK  leetcode accuracy    solved={lc_total}")

    gfg_path = DATA / "gfg.json"
    if gfg_path.exists():
        gfg_raw = json.loads(gfg_path.read_text(encoding="utf-8"))
        gfg_total = int(gfg_raw.get("total_problems_solved", 0) or 0)
        gfg_svg = (ASSETS / "gfg.svg").read_text(encoding="utf-8")
        if f">{gfg_total}</text>" not in gfg_svg:
            fail(f"gfg.svg missing exact solved count {gfg_total}")
        print(f"OK  gfg accuracy         solved={gfg_total}")

    cf_path = DATA / "codeforces.json"
    if cf_path.exists():
        cf_raw = json.loads(cf_path.read_text(encoding="utf-8"))
        cf_solved = int(cf_raw.get("solved", 0) or 0)
        cf_svg = (ASSETS / "codeforces.svg").read_text(encoding="utf-8")
        if f">{cf_solved}</text>" not in cf_svg:
            fail(f"codeforces.svg missing exact solved count {cf_solved}")
        print(f"OK  codeforces accuracy  solved={cf_solved}")

    # README image existence check
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', readme)
    if not imgs:
        fail("README.md has no <img> tags")
    for src in imgs:
        p = ROOT / src
        if not p.exists():
            fail(f"README.md references missing image: {src}")
    print(f"OK  README.md images     {len(imgs)}/{len(imgs)} exist")
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
