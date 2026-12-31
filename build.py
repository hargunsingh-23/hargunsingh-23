#!/usr/bin/env python3
"""Animated GitHub Profile README generator for Hargun Singh (hargunsingh-23).

One command (`python3 build.py`) regenerates:
  - assets/portrait-dots.webp (RGBA hex-dot portrait with bloom & lavender rim glow)
  - assets/face-crop.webp (tight headshot crop for the ID card)
  - assets/intro_dots.json (~6,500 coarser dots for the flying-dot intro)
  - assets/hero.svg (1000x480)
  - assets/header-about.svg (1000x64)
  - assets/about.svg (1000x540)
  - assets/divider.svg (1000x28)
  - assets/header-stats.svg (1000x64)
  - assets/stats.svg (1000x680)
  - assets/footer.svg (1000x76)
  - README.md

All SVGs use CSS @keyframes ONLY — zero SMIL (<animate>), zero <script>,
zero external fonts or URLs, base64 WebP embedded images, escaped XML entities.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import os
import random
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"

PROFILE = {
    "name": "Hargun Singh",
    "username": "hargunsingh-23",
    "role": "B.Tech CSE Student · ML & Software Developer",
    "extra": "MNNIT Allahabad '30 · 1st Sem CGPA: 9.29",
    "phrases": [
        "Building ML pipelines",
        "Flutter & Python dev",
        "Competitive programmer",
    ],
    "tagline": "Turning ideas into clean code, machine learning models, and interactive apps.",
    "github_url": "https://github.com/hargunsingh-23",
    "leetcode_username": "hargunsingh-23",
    "leetcode_url": "https://leetcode.com/u/hargunsingh-23/",
    "gfg_handle": "singhharaotf",
    "gfg_url": "https://www.geeksforgeeks.org/profile/singhharaotf",
    "cf_handle": "hargunsingh-23",
    "cf_url": "https://codeforces.com/profile/hargunsingh-23",
}

# Dreamy soft lavender dark theme (no space look, no harsh neon lines)
THEME = {
    "bg0": "#0e0a19",
    "bg1": "#19112c",
    "bg2": "#251a40",
    "card": "#1b1331",
    "card_border": "#44346b",
    "primary": "#c4b5fd",     # soft lavender
    "light": "#ede9fe",       # bright lavender-white
    "muted": "#b3a5d6",       # muted lilac
    "aurora1": "#a78bfa",     # violet glow
    "aurora2": "#d8b4fe",     # orchid mist
    "aurora3": "#8b5cf6",     # deep lavender
    "text": "#f5f3ff",
    "subtle": "#9e8ec7",
    # 3 colour-blind-safe chart colours (Okabe-Ito inspired on dark lavender)
    "chart1": "#7dd3fc",      # sky blue
    "chart2": "#fcd34d",      # amber gold
    "chart3": "#c4b5fd",      # lavender
}


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def wrap_text(text: str, max_chars: int, max_lines: int = 2) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = f"{cur} {w}".strip()
        if len(candidate) <= max_chars or not cur:
            cur = candidate
        else:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) == max_lines:
        last = lines[-1]
        if len(last) > max_chars - 3:
            last = last[: max_chars - 3].rstrip()
        if not last.endswith("…"):
            lines[-1] = last.rstrip("., ") + "…"
    return lines


def image_to_webp_data_url(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=6)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def _cleanup_mask_np(alpha: np.ndarray) -> np.ndarray:
    """Remove isolated specks, fill small internal holes, and smooth outer edges using numpy + Pillow."""
    mask_img = Image.fromarray((alpha >= 120).astype(np.uint8) * 255, mode="L")
    # Open (remove specks) then close (fill pinholes)
    mask_img = mask_img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    mask_img = mask_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    # Smooth outer edge softly
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=1.1))
    arr = np.asarray(mask_img, dtype=np.float32) / 255.0
    return np.clip((arr - 0.15) / 0.72, 0.0, 1.0)


def _auto_cutout_from_photo(img: Image.Image) -> Image.Image:
    """Cut subject from a plain background using border-color distance thresholding + numpy cleanup."""
    rgba = ImageOps.exif_transpose(img).convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]

    # Sample top strip + outer side strips of upper 70%
    border = np.concatenate([
        rgb[:4, :, :].reshape(-1, 3),
        rgb[: int(h * 0.7), :4, :].reshape(-1, 3),
        rgb[: int(h * 0.7), -4:, :].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)
    tol = float(np.clip(np.percentile(np.linalg.norm(border - bg_color, axis=1), 85) * 2.1 + 26.0, 32.0, 95.0))
    alpha = (dist > tol).astype(np.uint8) * 255
    clean = _cleanup_mask_np(alpha)
    out = arr.copy()
    out[:, :, 3] = np.clip(clean * 255.0, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGBA")


def load_clean_portrait() -> Image.Image:
    """Load me.jpg verbatim as-is (EXIF-transposed, NO cropping, NO background removal)."""
    photo_path = ROOT / "me.jpg"
    if not photo_path.exists():
        raise FileNotFoundError("Missing me.jpg in project root.")
    return ImageOps.exif_transpose(Image.open(photo_path)).convert("RGBA")


def build_portrait_assets(assets_dir: Path) -> dict[str, Any]:
    """Generate full uncropped B&W RGBA hex-dot portrait WebP, uncropped ID photo WebP, and flying intro dots JSON."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    full_img = load_clean_portrait()

    # 1) Save ZOOMED COLOURED head-and-shoulders crop for the swinging ID card
    iw, ih = full_img.size
    side = int(round(iw * 0.62))
    cx = int(round(iw * 0.45))
    y0 = max(0, int(round(ih * 0.24)))
    x0 = max(0, min(iw - side, cx - side // 2))
    y1 = min(ih, y0 + side)
    face_color = full_img.crop((x0, y0, x0 + side, y1)).resize((256, 256), Image.Resampling.LANCZOS)
    face_webp_path = assets_dir / "face-crop.webp"
    face_color.save(face_webp_path, format="WEBP", quality=92, method=6)
    bg_face = face_color

    # 2) Build full UNCROPPED black-and-white hex-dot portrait with crisp silver bloom & rounded corners
    target_h = 440
    target_w = int(round(iw * target_h / ih))
    small = full_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32)

    dot_canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dot_canvas)

    step = 4.2
    row_step = step * 0.866
    y = 2.0
    row = 0
    while y < target_h - 1:
        x_off = step * 0.5 if row % 2 else 0.0
        x = 2.0 + x_off
        while x < target_w - 1:
            ix, iy = int(min(target_w - 1, x)), int(min(target_h - 1, y))
            r, g, b, _a = arr[iy, ix]
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
            gray = int(np.clip((lum ** 0.85) * 236.0 + 16.0, 0, 255))
            rad = max(1.05, min(2.02, 1.0 + lum * 0.95))
            alpha_byte = int(min(255, 165 + lum * 90))
            col = (gray, gray, gray, alpha_byte)
            draw.ellipse((x - rad, y - rad, x + rad, y + rad), fill=col)
            x += step
        y += row_step
        row += 1

    # Soft rounded rectangle mask so corners feel dreamy without cropping subject
    corner_mask = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(corner_mask).rounded_rectangle((0, 0, target_w - 1, target_h - 1), radius=16, fill=255)
    masked_dots = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    masked_dots.paste(dot_canvas, (0, 0), corner_mask)

    # Soft silver bloom & subtle lavender rim glow
    bloom = masked_dots.filter(ImageFilter.GaussianBlur(radius=3.2))
    final_portrait = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    final_portrait.alpha_composite(bloom)
    final_portrait.alpha_composite(masked_dots)

    portrait_webp_path = assets_dir / "portrait-dots.webp"
    final_portrait.save(portrait_webp_path, format="WEBP", quality=88, method=6)

    # 3) Generate ~5,500 coarser monochrome intro dots across the full uncropped photo
    hero_ph = 436
    hero_pw = int(round(target_w * hero_ph / target_h))
    hero_left = 1000 - hero_pw - 38
    hero_top = (480 - hero_ph) // 2

    intro_step = 4.6
    intro_dots: list[list[Any]] = []
    iy_f = 2.0
    r_idx = 0
    while iy_f < target_h - 2:
        x_off = intro_step * 0.5 if r_idx % 2 else 0.0
        ix_f = 2.0 + x_off
        while ix_f < target_w - 2:
            px, py = int(min(target_w - 1, ix_f)), int(min(target_h - 1, iy_f))
            r, g, b, _a = arr[py, px]
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
            gray = int(np.clip((lum ** 0.85) * 236.0 + 16.0, 0, 255))
            hx = f"#{gray:02x}{gray:02x}{gray:02x}"
            cx = round(hero_left + ix_f * (hero_pw / target_w), 1)
            cy = round(hero_top + iy_f * (hero_ph / target_h), 1)
            rad = round(float(1.15 + lum * 1.1), 2)
            intro_dots.append([float(cx), float(cy), float(rad), hx])
            ix_f += intro_step
        iy_f += intro_step * 0.866
        r_idx += 1

    if len(intro_dots) < 3500:
        extra: list[list[Any]] = []
        rng_d = random.Random(7)
        for d in intro_dots:
            extra.append([round(d[0] + rng_d.uniform(-1.8, 1.8), 1), round(d[1] + rng_d.uniform(-1.8, 1.8), 1), round(max(1.0, d[2] * 0.82), 2), d[3]])
            if len(intro_dots) + len(extra) >= 5800:
                break
        intro_dots.extend(extra)
    elif len(intro_dots) > 8800:
        stride = len(intro_dots) / 7200.0
        intro_dots = [intro_dots[int(i * stride)] for i in range(7200)]

    (assets_dir / "intro_dots.json").write_text(json.dumps(intro_dots, separators=(",", ":")))

    return {
        "portrait_data_url": image_to_webp_data_url(final_portrait, quality=84),
        "face_data_url": image_to_webp_data_url(bg_face, quality=88),
        "hero_left": hero_left,
        "hero_top": hero_top,
        "hero_pw": hero_pw,
        "hero_ph": hero_ph,
        "intro_dots": intro_dots,
    }


def _gh_token() -> str | None:
    env_tok = os.environ.get("GITHUB_TOKEN", "").strip() or os.environ.get("GH_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        out = subprocess.check_output(["gh", "auth", "token"], text=True, stderr=subprocess.DEVNULL).strip()
        return out or None
    except Exception:
        return None


def _http_json(url: str, token: str | None = None, payload: dict[str, Any] | None = None) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "hargunsingh-23-profile-builder",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


EXTRA_ORGS = ["ML-LIT"]


def fetch_or_load_github_data(username: str, refresh: bool = False) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    user_p = DATA_DIR / "user.json"
    repos_p = DATA_DIR / "repos.json"
    ml_repos_p = DATA_DIR / "ml_lit_repos.json"
    langs_p = DATA_DIR / "languages.json"
    gql_p = DATA_DIR / "graphql.json"

    if refresh or not (user_p.exists() and repos_p.exists()):
        token = _gh_token()
        user = _http_json(f"https://api.github.com/users/{username}", token)
        repos = _http_json(f"https://api.github.com/users/{username}/repos?per_page=100&type=owner", token)
        org_repos: list[dict[str, Any]] = []
        for org in EXTRA_ORGS:
            try:
                fetched = _http_json(f"https://api.github.com/orgs/{org}/repos?per_page=100&type=all", token)
                org_repos.extend(r for r in fetched if not r.get("fork") and not r.get("private"))
            except Exception:
                pass
        langs: dict[str, dict[str, int]] = {}
        for r in [*repos, *org_repos]:
            if not r.get("fork"):
                key = r.get("full_name") or r["name"]
                try:
                    langs[key] = _http_json(r["languages_url"], token)
                except Exception:
                    langs[key] = {}
        gql_data: dict[str, Any] = {}
        if token:
            query = {
                "query": (
                    f'{{ user(login: "{username}") {{ '
                    "contributionsCollection { contributionCalendar { totalContributions "
                    "weeks { contributionDays { date contributionCount } } } } } }"
                )
            }
            try:
                gql_data = _http_json("https://api.github.com/graphql", token, query)
            except Exception:
                gql_data = {}
        user_p.write_text(json.dumps(user, indent=2))
        repos_p.write_text(json.dumps(repos, indent=2))
        ml_repos_p.write_text(json.dumps(org_repos, indent=2))
        langs_p.write_text(json.dumps(langs, indent=2))
        if gql_data:
            gql_p.write_text(json.dumps(gql_data, indent=2))

    user = json.loads(user_p.read_text())
    all_repos = json.loads(repos_p.read_text())
    ml_repos = json.loads(ml_repos_p.read_text()) if ml_repos_p.exists() else []
    langs = json.loads(langs_p.read_text()) if langs_p.exists() else {}
    gql = json.loads(gql_p.read_text()) if gql_p.exists() else {}

    # Personal public non-fork repos (keep stats strictly honest to personal account)
    own_repos = [r for r in all_repos if not r.get("fork") and not r.get("private")]
    own_repos.sort(key=lambda r: (r.get("stargazers_count", 0), r.get("pushed_at", "")), reverse=True)

    # Personal showcase excludes the special profile README repo itself
    personal_showcase = [r for r in own_repos if r.get("name", "").lower() != username.lower()]
    org_showcase = [r for r in ml_repos if not r.get("fork") and not r.get("private")]
    org_showcase.sort(key=lambda r: (r.get("stargazers_count", 0), r.get("pushed_at", "")), reverse=True)

    # Featured cards: ML-LIT org repos + top 4 personal repos (deduped by full_name)
    seen_full: set[str] = set()
    featured_repos: list[dict[str, Any]] = []
    for r in [*org_showcase, *personal_showcase[:4]]:
        full = r.get("full_name") or f"{username}/{r.get('name', '')}"
        if full not in seen_full:
            seen_full.add(full)
            featured_repos.append(r)

    # Aggregate language bytes across personal public non-fork repos
    lang_totals: dict[str, int] = {}
    for repo in own_repos:
        full = repo.get("full_name") or repo["name"]
        repo_langs = langs.get(full) or langs.get(repo["name"], {})
        for lang_name, n_bytes in repo_langs.items():
            lang_totals[lang_name] = lang_totals.get(lang_name, 0) + int(n_bytes)

    # Contribution calendar (GraphQL) or empty 30-day REST fallback
    days: list[dict[str, Any]] = []
    total_contribs = 0
    cal = (
        gql.get("data", {})
        .get("user", {})
        .get("contributionsCollection", {})
        .get("contributionCalendar")
    )
    if cal:
        total_contribs = int(cal.get("totalContributions", 0))
        for wk in cal.get("weeks", []):
            days.extend(wk.get("contributionDays", []))
    else:
        today = datetime.now(timezone.utc).date()
        days = [{"date": (today - timedelta(days=i)).isoformat(), "contributionCount": 0} for i in range(29, -1, -1)]

    last_30 = days[-30:] if len(days) >= 30 else days
    total_stars = sum(int(r.get("stargazers_count", 0)) for r in own_repos)
    total_forks = sum(int(r.get("forks_count", 0)) for r in own_repos)

    return {
        "user": user,
        "repos": own_repos,
        "top_repos": featured_repos,
        "lang_totals": lang_totals,
        "total_stars": total_stars,
        "total_forks": total_forks,
        "followers": int(user.get("followers", 0)),
        "public_repos": len(own_repos),
        "total_contributions": total_contribs,
        "last_30_days": last_30,
    }


def _dreamy_bg_defs(uid: str) -> str:
    return f"""
    <linearGradient id="bg-{uid}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{THEME['bg0']}"/>
      <stop offset="52%" stop-color="{THEME['bg1']}"/>
      <stop offset="100%" stop-color="{THEME['bg2']}"/>
    </linearGradient>
    <radialGradient id="aur1-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{THEME['aurora1']}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{THEME['aurora1']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="aur2-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{THEME['aurora2']}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{THEME['aurora2']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="aur3-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{THEME['aurora3']}" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="{THEME['aurora3']}" stop-opacity="0"/>
    </radialGradient>
    <pattern id="dotgrid-{uid}" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.85" fill="{THEME['primary']}" fill-opacity="0.10"/>
    </pattern>
    <filter id="glow-{uid}" x="-25%" y="-25%" width="150%" height="150%">
      <feGaussianBlur stdDeviation="3.2" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    """


def _dreamy_bg_layers(uid: str, w: int, h: int, seed: int) -> str:
    rng = random.Random(seed)
    bokeh = []
    for i in range(7):
        bx = rng.randint(40, w - 40)
        by = rng.randint(30, h - 30)
        br = rng.randint(18, 44)
        bokeh.append(
            f'<circle class="bokeh b{i % 3}" cx="{bx}" cy="{by}" r="{br}" '
            f'fill="{THEME["primary"] if i % 2 == 0 else THEME["aurora2"]}" fill-opacity="0.045"/>'
        )
    stars = []
    for i in range(18):
        sx = rng.randint(24, w - 24)
        sy = rng.randint(18, h - 18)
        sr = round(rng.uniform(0.9, 2.2), 1)
        dur = round(rng.uniform(2.6, 5.2), 2)
        del_s = round(rng.uniform(0.0, 3.0), 2)
        stars.append(
            f'<circle cx="{sx}" cy="{sy}" r="{sr}" fill="{THEME["light"]}" '
            f'style="animation:twinkle {dur}s ease-in-out {del_s}s infinite"/>'
        )
    return f"""
    <rect width="{w}" height="{h}" rx="20" fill="url(#bg-{uid})"/>
    <rect width="{w}" height="{h}" rx="20" fill="url(#dotgrid-{uid})"/>
    <ellipse class="aur-a" cx="{int(w*0.22)}" cy="{int(h*0.28)}" rx="{int(w*0.32)}" ry="{int(h*0.52)}" fill="url(#aur1-{uid})"/>
    <ellipse class="aur-b" cx="{int(w*0.78)}" cy="{int(h*0.68)}" rx="{int(w*0.36)}" ry="{int(h*0.54)}" fill="url(#aur2-{uid})"/>
    <ellipse class="aur-c" cx="{int(w*0.55)}" cy="{int(h*0.16)}" rx="{int(w*0.28)}" ry="{int(h*0.38)}" fill="url(#aur3-{uid})"/>
    {''.join(bokeh)}
    {''.join(stars)}
    <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="19.5" fill="none" stroke="{THEME['card_border']}" stroke-width="1.2" stroke-opacity="0.75"/>
    """


def _type_tspans(text: str, start_delay: float, step: float, cls: str = "ch") -> tuple[str, float]:
    parts: list[str] = []
    t = start_delay
    for ch in text:
        safe = esc(ch)
        if ch == " ":
            parts.append(f'<tspan class="{cls}" style="animation-delay:{t:.2f}s"> </tspan>')
        else:
            parts.append(f'<tspan class="{cls}" style="animation-delay:{t:.2f}s">{safe}</tspan>')
        t += step
    return "".join(parts), t


def generate_hero_svg(portrait: dict[str, Any], name: str, role: str, extra: str, tagline: str, phrases: list[str]) -> str:
    w, h = 1000, 480
    uid = "hero"
    left_pad = 54
    max_text_w = max(280, portrait["hero_left"] - left_pad - 24)

    # Fit font sizes dynamically so text NEVER collides with the portrait
    name_size = min(46, max(22, int(max_text_w / max(1, len(name) * 0.62))))
    role_size = min(17, max(12, int(max_text_w / max(1, len(role) * 0.56))))
    extra_size = min(14, max(11, int(max_text_w / max(1, len(extra) * 0.55))))

    hi_spans, t = _type_tspans("HI, I'M", 0.35, 0.055)
    name_spans, t = _type_tspans(name, t + 0.12, min(0.065, 0.85 / max(1, len(name))))
    role_spans, t = _type_tspans(role, t + 0.15, min(0.025, 0.7 / max(1, len(role))))
    extra_spans, t = _type_tspans(extra, t + 0.12, min(0.022, 0.6 / max(1, len(extra))))

    tag_lines = wrap_text(tagline, max(32, int(max_text_w / 7.8)), max_lines=3)
    tag_svg_parts: list[str] = []
    ty = 312
    for idx, line in enumerate(tag_lines):
        lsp, t = _type_tspans(line, t + 0.08, 0.015)
        tag_svg_parts.append(
            f'<text x="{left_pad}" y="{ty + idx * 22}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" '
            f'font-size="14" fill="{THEME["muted"]}">{lsp}</text>'
        )

    # Build flying intro dots using CSS custom properties (--dx, --dy, --delay)
    rng = random.Random(42)
    dot_nodes: list[str] = []
    for x, y, r, hx in portrait["intro_dots"]:
        dx = round(rng.uniform(-520, 420), 1)
        dy = round(rng.uniform(-280, 280), 1)
        dly = round(rng.uniform(0.0, 1.05), 2)
        dot_nodes.append(
            f'<circle class="idot" cx="{x}" cy="{y}" r="{r}" fill="{hx}" '
            f'style="--dx:{dx}px;--dy:{dy}px;--dl:{dly}s"/>'
        )

    # Looping 3 phrases as "> phrase" with cursor
    phrase_texts = []
    for i, ph in enumerate(phrases[:3]):
        phrase_texts.append(
            f'<text class="ph p{i}" x="{left_pad + 18}" y="418" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" '
            f'font-size="15.5" font-weight="600" fill="{THEME["light"]}">{esc(ph)}</text>'
        )

    px, py, pw, ph_h = portrait["hero_left"], portrait["hero_top"], portrait["hero_pw"], portrait["hero_ph"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title-{uid}">
  <title id="title-{uid}">{esc(name)} — Animated Lavender Hero Banner</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <linearGradient id="nameGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#f5f3ff"/>
      <stop offset="55%" stop-color="{THEME['primary']}"/>
      <stop offset="100%" stop-color="{THEME['aurora2']}"/>
    </linearGradient>
    <linearGradient id="sweepGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="0"/>
      <stop offset="50%" stop-color="{THEME['light']}" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
    </linearGradient>
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <clipPath id="portClip"><rect x="{px}" y="{py}" width="{pw}" height="{ph_h}"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.22}} 50%{{opacity:0.95}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(38px,22px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-34px,-20px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(22px,26px)}} }}
      @keyframes flyIn {{
        0%   {{ transform: translate(var(--dx), var(--dy)); opacity: 0; }}
        18%  {{ opacity: 0.92; }}
        78%  {{ transform: translate(0px, 0px); opacity: 0.96; }}
        100% {{ transform: translate(0px, 0px); opacity: 0; }}
      }}
      @keyframes portFade {{ 0%,60%{{opacity:0}} 100%{{opacity:1}} }}
      @keyframes sweepMove {{ 0%,65%{{transform:translateX(-280px);opacity:0}} 75%{{opacity:1}} 100%{{transform:translateX(360px);opacity:0}} }}
      @keyframes typeIn {{ from{{fill-opacity:0}} to{{fill-opacity:1}} }}
      @keyframes blink {{ 0%,49%{{opacity:1}} 50%,100%{{opacity:0}} }}
      @keyframes ph0 {{ 0%,4%{{opacity:0}} 7%,30%{{opacity:1}} 34%,100%{{opacity:0}} }}
      @keyframes ph1 {{ 0%,34%{{opacity:0}} 37%,62%{{opacity:1}} 66%,100%{{opacity:0}} }}
      @keyframes ph2 {{ 0%,66%{{opacity:0}} 69%,95%{{opacity:1}} 100%{{opacity:0}} }}
      .aur-a {{ animation: driftA 11s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 13s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 9s ease-in-out infinite; }}
      .idot {{
        transform: translate(var(--dx), var(--dy));
        opacity: 0;
        animation: flyIn 3.1s cubic-bezier(0.22, 1, 0.36, 1) var(--dl) forwards;
      }}
      .portrait-img {{ opacity: 0; animation: portFade 3.4s ease-out forwards; }}
      .light-sweep {{ animation: sweepMove 3.9s ease-in-out forwards; }}
      .ch {{ fill-opacity: 0; animation: typeIn 0.08s ease-out forwards; }}
      .ph {{ opacity: 0; }}
      .p0 {{ animation: ph0 9s linear 3.4s infinite; }}
      .p1 {{ animation: ph1 9s linear 3.4s infinite; }}
      .p2 {{ animation: ph2 9s linear 3.4s infinite; }}
      .cur {{ animation: blink 0.9s steps(1,end) infinite; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 101)}
    <!-- Flying intro dots (~6,500) -->
    <g>{''.join(dot_nodes)}</g>
    <!-- Final bloomed RGBA hex-dot portrait -->
    <image class="portrait-img" x="{px}" y="{py}" width="{pw}" height="{ph_h}" href="{portrait['portrait_data_url']}"/>
    <!-- Subtle diagonal light sweep -->
    <g clip-path="url(#portClip)">
      <rect class="light-sweep" x="{px}" y="{py-20}" width="110" height="{ph_h+40}" fill="url(#sweepGrad)" transform="skewX(-18)"/>
    </g>
    <!-- Left column typography -->
    <text x="{left_pad}" y="128" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="13.5" font-weight="600" letter-spacing="3.2" fill="{THEME['primary']}">{hi_spans}</text>
    <text x="{left_pad}" y="186" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" font-size="{name_size}" font-weight="800" fill="url(#nameGrad)" filter="url(#glow-{uid})">{name_spans}</text>
    <text x="{left_pad}" y="230" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" font-size="{role_size}" font-weight="600" fill="{THEME['text']}">{role_spans}</text>
    <text x="{left_pad}" y="258" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="{extra_size}" fill="{THEME['primary']}">{extra_spans}</text>
    <line x1="{left_pad}" y1="280" x2="{left_pad + 180}" y2="280" stroke="{THEME['primary']}" stroke-opacity="0.38" stroke-width="1.2"/>
    {''.join(tag_svg_parts)}
    <!-- Looping phrase pill -->
    <rect x="{left_pad - 6}" y="392" width="{min(max_text_w, 360)}" height="40" rx="10" fill="{THEME['card']}" fill-opacity="0.72" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="{left_pad + 4}" y="418" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="15.5" font-weight="700" fill="{THEME['primary']}">&gt;</text>
    {''.join(phrase_texts)}
    <rect class="cur" x="{left_pad + 278}" y="405" width="8" height="17" rx="1.5" fill="{THEME['primary']}"/>
  </g>
</svg>
"""


def generate_header_svg(uid: str, title: str, subtitle: str) -> str:
    w, h = 1000, 64
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">{esc(title)}</title>
  <defs>
    <linearGradient id="hg-{uid}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{THEME['primary']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{THEME['primary']}" stop-opacity="0.7"/>
      <stop offset="100%" stop-color="{THEME['primary']}" stop-opacity="0"/>
    </linearGradient>
    <style>
      @keyframes pulseGlow {{ 0%,100%{{opacity:0.55}} 50%{{opacity:1}} }}
      .dotp {{ animation: pulseGlow 2.8s ease-in-out infinite; }}
    </style>
  </defs>
  <line x1="20" y1="32" x2="365" y2="32" stroke="url(#hg-{uid})" stroke-width="1.2"/>
  <circle class="dotp" cx="378" cy="32" r="3" fill="{THEME['primary']}"/>
  <text x="500" y="37" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="15" font-weight="700" letter-spacing="3.5" fill="{THEME['light']}">{esc(title.upper())}</text>
  <circle class="dotp" cx="622" cy="32" r="3" fill="{THEME['primary']}"/>
  <line x1="635" y1="32" x2="980" y2="32" stroke="url(#hg-{uid})" stroke-width="1.2"/>
  <text x="500" y="55" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="11.5" fill="{THEME['subtle']}">{esc(subtitle)}</text>
</svg>
"""


def generate_divider_svg() -> str:
    w, h = 1000, 28
    dots = []
    for i in range(9):
        cx = 380 + i * 30
        r = 2.6 if i == 4 else 1.5
        dots.append(f'<circle cx="{cx}" cy="14" r="{r}" fill="{THEME["primary"]}" fill-opacity="{0.9 if i==4 else 0.45}"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-div">
  <title id="t-div">Section Divider</title>
  <line x1="60" y1="14" x2="355" y2="14" stroke="{THEME['card_border']}" stroke-width="1"/>
  {''.join(dots)}
  <line x1="645" y1="14" x2="940" y2="14" stroke="{THEME['card_border']}" stroke-width="1"/>
</svg>
"""


def generate_about_svg(portrait: dict[str, Any], data: dict[str, Any], name: str, role: str, extra: str) -> str:
    top = data["top_repos"]
    w = 1000
    card_h = 102
    card_gap = 14
    h = max(540, 48 + len(top) * (card_h + card_gap) + 28)
    uid = "about"
    role_lines = wrap_text(role, 31, max_lines=2)
    extra_disp = extra if len(extra) <= 44 else extra[:41].rstrip() + "…"
    role_svg = "".join(
        f'<text x="155" y="{368 + i * 14}" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="10.8" fill="{THEME["light"]}">{esc(line)}</text>'
        for i, line in enumerate(role_lines)
    )
    extra_y = 368 + len(role_lines) * 14 + 6

    # Barcode lines for ID card
    rng_b = random.Random(23)
    barcode = []
    bx = 64
    while bx < 246:
        bw = rng_b.choice([2, 3, 5])
        if bx + bw > 246:
            break
        barcode.append(f'<rect x="{bx}" y="424" width="{bw}" height="24" rx="0.5" fill="{THEME["light"]}" fill-opacity="{rng_b.uniform(0.45,0.88):.2f}"/>')
        bx += bw + rng_b.choice([2, 3, 4])

    # Featured project cards (ML-LIT org repos + top personal repos)
    repo_cards: list[str] = []
    lang_colors = {
        "Python": THEME["chart1"],
        "TypeScript": THEME["chart3"],
        "Dart": THEME["chart2"],
        "JavaScript": THEME["chart2"],
        "Jupyter Notebook": THEME["chart2"],
    }

    for idx, repo in enumerate(top):
        ry = 48 + idx * (card_h + card_gap)
        owner = (repo.get("owner") or {}).get("login", "")
        is_org = owner.lower() == "ml-lit"
        rname = repo.get("full_name") if is_org else repo.get("name", "repo")
        rdesc_raw = (repo.get("description") or "No description provided.").strip()
        rdesc_lines = wrap_text(rdesc_raw, 64, max_lines=2)
        rlang = repo.get("language") or "Code"
        lcol = lang_colors.get(rlang, THEME["primary"])
        stars = int(repo.get("stargazers_count", 0))
        forks = int(repo.get("forks_count", 0))
        updated = (repo.get("pushed_at") or repo.get("updated_at") or "")[:10]

        desc_svg = "".join(
            f'<text x="366" y="{ry + 50 + li * 16}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" '
            f'font-size="12" fill="{THEME["muted"]}">{esc(line)}</text>'
            for li, line in enumerate(rdesc_lines)
        )
        org_pill = (
            f'<rect x="728" y="{ry + 15}" width="72" height="17" rx="4" fill="{THEME["chart3"]}" fill-opacity="0.16" stroke="{THEME["chart3"]}" stroke-opacity="0.55" stroke-width="0.9"/>'
            f'<text x="764" y="{ry + 27}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9" font-weight="700" fill="{THEME["light"]}">ML-LIT ORG</text>'
            if is_org
            else ""
        )
        repo_cards.append(f"""
        <g class="rcard" style="animation-delay:{0.18 + idx * 0.10:.2f}s">
          <rect x="336" y="{ry}" width="626" height="{card_h}" rx="14" fill="{THEME['card']}" fill-opacity="0.82" stroke="{THEME['primary'] if is_org else THEME['card_border']}" stroke-opacity="{0.65 if is_org else 1}" stroke-width="1"/>
          <rect x="352" y="{ry + 16}" width="10" height="14" rx="2" fill="none" stroke="{THEME['primary']}" stroke-width="1.4"/>
          <line x1="355" y1="{ry + 21}" x2="359" y2="{ry + 21}" stroke="{THEME['primary']}" stroke-width="1.2"/>
          <text x="370" y="{ry + 28}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="14.5" font-weight="700" fill="{THEME['text']}">{esc(rname)}</text>
          {org_pill}
          <text x="942" y="{ry + 27}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11" fill="{THEME['subtle']}">Updated {esc(updated)}</text>
          {desc_svg}
          <circle cx="371" cy="{ry + 85}" r="4" fill="{lcol}"/>
          <text x="382" y="{ry + 89}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{THEME['light']}">{esc(rlang)}</text>
          <text x="530" y="{ry + 89}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{THEME['muted']}">★ {stars}</text>
          <text x="590" y="{ry + 89}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{THEME['muted']}">⑂ {forks}</text>
        </g>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">About {esc(name)} and Featured GitHub Repositories</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <clipPath id="faceClip"><circle cx="155" cy="210" r="64"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.2}} 50%{{opacity:0.9}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(28px,18px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-26px,-18px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(16px,22px)}} }}
      @keyframes swing {{
        0%,100% {{ transform: rotate(-2.2deg); }}
        50%     {{ transform: rotate(2.2deg); }}
      }}
      @keyframes cardRise {{
        from {{ opacity: 0; transform: translateY(14px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
      }}
      .aur-a {{ animation: driftA 12s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 14s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 10s ease-in-out infinite; }}
      .lanyard {{ transform-origin: 155px 0px; animation: swing 5.2s ease-in-out infinite; }}
      .rcard {{ opacity: 0; animation: cardRise 0.6s ease-out forwards; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 202)}
    <!-- Swinging ID Card on Lanyard -->
    <g class="lanyard">
      <line x1="128" y1="0" x2="148" y2="156" stroke="{THEME['primary']}" stroke-width="5" stroke-opacity="0.65"/>
      <line x1="182" y1="0" x2="162" y2="156" stroke="{THEME['aurora2']}" stroke-width="5" stroke-opacity="0.55"/>
      <g transform="translate(0,60)">
        <rect x="139" y="88" width="32" height="18" rx="5" fill="#2d2150" stroke="{THEME['primary']}" stroke-width="1.2"/>
        <rect x="38" y="102" width="234" height="378" rx="18" fill="#18102d" fill-opacity="0.94" stroke="{THEME['primary']}" stroke-width="1.3" stroke-opacity="0.65"/>
        <rect x="128" y="114" width="54" height="7" rx="3.5" fill="{THEME['bg0']}" stroke="{THEME['card_border']}" stroke-width="1"/>
        <circle cx="155" cy="210" r="68" fill="none" stroke="{THEME['primary']}" stroke-width="2" stroke-opacity="0.78" filter="url(#glow-{uid})"/>
        <image x="91" y="146" width="128" height="128" href="{portrait['face_data_url']}" clip-path="url(#faceClip)" preserveAspectRatio="xMidYMid slice"/>
        <text x="155" y="308" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="21" font-weight="800" fill="{THEME['text']}">{esc(name if len(name)<=20 else name[:18]+'…')}</text>
        <text x="155" y="330" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{THEME['primary']}">@{esc(PROFILE['username'])}</text>
        <line x1="68" y1="348" x2="242" y2="348" stroke="{THEME['card_border']}" stroke-width="1"/>
        {role_svg}
        <text x="155" y="{extra_y}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9.5" fill="{THEME['muted']}">{esc(extra_disp)}</text>
        {''.join(barcode)}
        <text x="155" y="464" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9" letter-spacing="2" fill="{THEME['subtle']}">DEV-ID · MNNIT-30</text>
      </g>
    </g>
    <!-- Featured Repo Cards -->
    <text x="336" y="32" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11" letter-spacing="2.2" fill="{THEME['primary']}">FEATURED PROJECTS ({len(top)}) · ML-LIT + PERSONAL</text>
    {''.join(repo_cards)}
  </g>
</svg>
"""


def _line_path(vals: list[float], x0: float, y0: float, pw: float, ph: float, max_v: float) -> str:
    if not vals:
        return ""
    step_x = pw / max(1, len(vals) - 1)
    pts = []
    for i, v in enumerate(vals):
        px = x0 + i * step_x
        py = y0 + ph - (v / max(1.0, max_v)) * ph
        pts.append(f"{px:.1f},{py:.1f}")
    return "M " + " L ".join(pts)


def _donut_arcs(slices: list[tuple[str, float, str]], cx: float, cy: float, r: float) -> tuple[str, str]:
    total = sum(v for _, v, _ in slices)
    circ = 2.0 * math.pi * r
    if total <= 0:
        ring = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{THEME["card_border"]}" stroke-width="20"/>'
        lbl = f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" fill="{THEME["subtle"]}">No stars yet</text>'
        return ring, lbl
    arcs: list[str] = []
    offset = 0.0
    for idx, (_name, val, col) in enumerate(slices):
        seg = (val / total) * circ
        arcs.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="20" '
            f'stroke-dasharray="{seg:.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
            f'transform="rotate(-90 {cx} {cy})"/>'
        )
        offset += seg
    center = f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="700" fill="{THEME["text"]}">{len(slices)}</text>'
    return "".join(arcs), center


def generate_stats_svg(data: dict[str, Any]) -> str:
    w, h = 1000, 680
    uid = "stats"

    tiles = [
        ("STARS", str(data["total_stars"]), THEME["chart2"]),
        ("FORKS", str(data["total_forks"]), THEME["chart1"]),
        ("FOLLOWERS", str(data["followers"]), THEME["chart3"]),
        ("CONTRIBS (1Y)", str(data["total_contributions"]), THEME["chart1"]),
        ("PUBLIC REPOS", str(data["public_repos"]), THEME["chart3"]),
    ]
    tile_svgs = []
    tw = 176
    gap = 14
    tx0 = 32
    for i, (label, val, col) in enumerate(tiles):
        tx = tx0 + i * (tw + gap)
        tile_svgs.append(f"""
        <rect x="{tx}" y="34" width="{tw}" height="96" rx="14" fill="{THEME['card']}" fill-opacity="0.86" stroke="{THEME['card_border']}" stroke-width="1"/>
        <text x="{tx + 20}" y="66" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" letter-spacing="1.6" fill="{THEME['muted']}">{esc(label)}</text>
        <text x="{tx + 20}" y="106" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="30" font-weight="800" fill="{col}" filter="url(#glow-{uid})">{esc(val)}</text>
        """)

    # 30-day charts
    days = data["last_30_days"]
    contrib_vals = [float(d.get("contributionCount", 0)) for d in days]
    max_c = max(1.0, max(contrib_vals) if contrib_vals else 1.0)
    d_start = (days[0]["date"][5:] if days else "")
    d_end = (days[-1]["date"][5:] if days else "")
    contrib_path = _line_path(contrib_vals, 68, 206, 404, 134, max_c)

    # Cumulative forks series (exact current total_forks across the 30-day window)
    fork_vals = [float(data["total_forks"]) for _ in range(max(2, len(days)))]
    max_f = max(1.0, max(fork_vals))
    fork_path = _line_path(fork_vals, 536, 206, 404, 134, max_f)

    # Donuts (3 colour-blind-safe colours: chart1, chart2, chart3)
    sorted_langs = sorted(data["lang_totals"].items(), key=lambda kv: kv[1], reverse=True)
    top_langs = sorted_langs[:2]
    other_bytes = sum(v for _, v in sorted_langs[2:])
    lang_slices: list[tuple[str, float, str]] = []
    palette = [THEME["chart1"], THEME["chart3"], THEME["chart2"]]
    for i, (ln, lb) in enumerate(top_langs):
        lang_slices.append((ln, float(lb), palette[i % 3]))
    if other_bytes > 0:
        lang_slices.append(("Other", float(other_bytes), THEME["chart2"]))
    total_bytes = max(1.0, sum(v for _, v, _ in lang_slices))
    lang_arcs, lang_center = _donut_arcs(lang_slices, 168, 530, 62)
    lang_legend = "".join(
        f'<circle cx="272" cy="{496 + i * 32}" r="5" fill="{col}"/>'
        f'<text x="286" y="{501 + i * 32}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" fill="{THEME["text"]}">'
        f'{esc(nm)} · {val / total_bytes * 100:.1f}%</text>'
        for i, (nm, val, col) in enumerate(lang_slices)
    )

    star_slices = [
        (r["name"], float(r.get("stargazers_count", 0)), palette[i % 3])
        for i, r in enumerate(data["top_repos"])
        if int(r.get("stargazers_count", 0)) > 0
    ]
    star_arcs, star_center = _donut_arcs(star_slices, 636, 530, 62)
    if star_slices:
        star_legend = "".join(
            f'<circle cx="740" cy="{496 + i * 32}" r="5" fill="{col}"/>'
            f'<text x="754" y="{501 + i * 32}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" fill="{THEME["text"]}">'
            f'{esc(nm[:16])} · {int(val)}</text>'
            for i, (nm, val, col) in enumerate(star_slices)
        )
    else:
        star_legend = (
            f'<text x="738" y="524" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" fill="{THEME["muted"]}">'
            f'0 stars across {data["public_repos"]} repos</text>'
            f'<text x="738" y="546" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" fill="{THEME["subtle"]}">'
            f'Live from GitHub API</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">GitHub Statistics for {esc(PROFILE['username'])}</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.2}} 50%{{opacity:0.9}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(28px,16px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-26px,-18px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(16px,22px)}} }}
      @keyframes drawLine {{ from {{ stroke-dashoffset: 1400; }} to {{ stroke-dashoffset: 0; }} }}
      .aur-a {{ animation: driftA 12s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 15s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 10s ease-in-out infinite; }}
      .line-anim {{ stroke-dasharray: 1400; stroke-dashoffset: 1400; animation: drawLine 2.4s ease-out 0.35s forwards; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 303)}
    {''.join(tile_svgs)}

    <!-- Line Chart 1: Daily Contributions (30d) -->
    <rect x="32" y="156" width="460" height="226" rx="16" fill="{THEME['card']}" fill-opacity="0.84" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="56" y="186" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" font-weight="700" letter-spacing="1.6" fill="{THEME['light']}">DAILY CONTRIBUTIONS (30 DAYS)</text>
    <line x1="68" y1="340" x2="472" y2="340" stroke="{THEME['card_border']}" stroke-width="1"/>
    <line x1="68" y1="273" x2="472" y2="273" stroke="{THEME['card_border']}" stroke-width="0.7" stroke-dasharray="3 4"/>
    <path class="line-anim" d="{contrib_path}" fill="none" stroke="{THEME['chart1']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#glow-{uid})"/>
    <text x="68" y="362" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['subtle']}">{esc(d_start)}</text>
    <text x="472" y="362" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['subtle']}">{esc(d_end)}</text>
    <text x="58" y="212" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" fill="{THEME['subtle']}">{int(max_c)}</text>

    <!-- Line Chart 2: Cumulative Forks (30d) -->
    <rect x="508" y="156" width="460" height="226" rx="16" fill="{THEME['card']}" fill-opacity="0.84" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="532" y="186" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" font-weight="700" letter-spacing="1.6" fill="{THEME['light']}">CUMULATIVE FORKS (30 DAYS)</text>
    <line x1="536" y1="340" x2="940" y2="340" stroke="{THEME['card_border']}" stroke-width="1"/>
    <line x1="536" y1="273" x2="940" y2="273" stroke="{THEME['card_border']}" stroke-width="0.7" stroke-dasharray="3 4"/>
    <path class="line-anim" d="{fork_path}" fill="none" stroke="{THEME['chart2']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    <text x="536" y="362" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['subtle']}">{esc(d_start)}</text>
    <text x="940" y="362" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['subtle']}">{esc(d_end)}</text>
    <text x="526" y="212" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" fill="{THEME['subtle']}">{data['total_forks']}</text>

    <!-- Donut 1: Languages by Bytes -->
    <rect x="32" y="408" width="460" height="236" rx="16" fill="{THEME['card']}" fill-opacity="0.84" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="56" y="438" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" font-weight="700" letter-spacing="1.6" fill="{THEME['light']}">LANGUAGES BY BYTES</text>
    {lang_arcs}
    {lang_center}
    {lang_legend}

    <!-- Donut 2: Stars by Repo -->
    <rect x="508" y="408" width="460" height="236" rx="16" fill="{THEME['card']}" fill-opacity="0.84" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="532" y="438" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" font-weight="700" letter-spacing="1.6" fill="{THEME['light']}">STARS BY REPOSITORY</text>
    {star_arcs}
    {star_center}
    {star_legend}
  </g>
</svg>
"""


def fetch_or_load_leetcode_data(username: str, refresh: bool = False) -> dict[str, Any]:
    """Fetch live LeetCode stats via public GraphQL API, caching to data/leetcode.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "leetcode.json"
    raw: dict[str, Any] | None = None

    if refresh or not cache_path.exists():
        query = (
            "query getUserProfile($username: String!) {"
            " matchedUser(username: $username) {"
            "  username"
            "  profile { ranking reputation realName }"
            "  submitStats: submitStatsGlobal { acSubmissionNum { difficulty count submissions } }"
            "  userCalendar { streak totalActiveDays }"
            " }"
            " allQuestionsCount { difficulty count }"
            "}"
        )
        payload = json.dumps({"query": query, "variables": {"username": username}}).encode("utf-8")
        req = urllib.request.Request(
            "https://leetcode.com/graphql",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Referer": "https://leetcode.com",
                "User-Agent": "Mozilla/5.0 (compatible; GitHubProfileBuilder/1.0)",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if parsed.get("data", {}).get("matchedUser"):
                    raw = parsed["data"]
                    cache_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"WARN: LeetCode fetch failed ({exc}); using cache if available.")

    if raw is None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))

    if raw is None:
        return {
            "username": username,
            "total_solved": 0,
            "total_all": 0,
            "easy_solved": 0,
            "easy_total": 0,
            "medium_solved": 0,
            "medium_total": 0,
            "hard_solved": 0,
            "hard_total": 0,
            "streak": 0,
            "active_days": 0,
            "ranking": 0,
        }

    user = raw.get("matchedUser") or {}
    ac_list = (user.get("submitStats") or {}).get("acSubmissionNum") or []
    all_list = raw.get("allQuestionsCount") or []
    ac_map = {item["difficulty"]: int(item["count"]) for item in ac_list}
    all_map = {item["difficulty"]: int(item["count"]) for item in all_list}
    cal = user.get("userCalendar") or {}
    prof = user.get("profile") or {}
    return {
        "username": user.get("username", username),
        "total_solved": ac_map.get("All", 0),
        "total_all": all_map.get("All", 0),
        "easy_solved": ac_map.get("Easy", 0),
        "easy_total": all_map.get("Easy", 0),
        "medium_solved": ac_map.get("Medium", 0),
        "medium_total": all_map.get("Medium", 0),
        "hard_solved": ac_map.get("Hard", 0),
        "hard_total": all_map.get("Hard", 0),
        "streak": int(cal.get("streak", 0)),
        "active_days": int(cal.get("totalActiveDays", 0)),
        "ranking": int(prof.get("ranking", 0)),
    }


def generate_leetcode_svg(lc: dict[str, Any]) -> str:
    w, h = 1000, 270
    uid = "lc"

    total_solved = lc["total_solved"]
    total_all = max(1, lc["total_all"])
    pct = total_solved / total_all

    # Progress ring (left)
    cx, cy, r = 136, 138, 66
    circ = 2.0 * math.pi * r
    seg = max(0.0, min(1.0, pct)) * circ
    ring_arc = ""
    if total_solved > 0:
        ring_arc = (
            f'<circle class="lc-ring" cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{THEME["chart1"]}" '
            f'stroke-width="14" stroke-linecap="round" stroke-dasharray="{seg:.2f} {circ:.2f}" '
            f'transform="rotate(-90 {cx} {cy})" filter="url(#glow-{uid})"/>'
        )

    # Easy / Medium / Hard horizontal progress bars (center)
    bars = [
        ("EASY", lc["easy_solved"], lc["easy_total"], THEME["chart1"]),
        ("MEDIUM", lc["medium_solved"], lc["medium_total"], THEME["chart2"]),
        ("HARD", lc["hard_solved"], lc["hard_total"], THEME["chart3"]),
    ]
    bar_svgs = []
    bx, bw = 278, 360
    for i, (label, solved, total, col) in enumerate(bars):
        by = 70 + i * 58
        frac = (solved / max(1, total)) if total > 0 else 0.0
        fill_w = max(0.0, min(1.0, frac)) * bw
        fill_rect = (
            f'<rect class="lc-bar" x="{bx}" y="{by + 12}" width="{fill_w:.2f}" height="10" rx="5" fill="{col}"/>'
            if solved > 0
            else ""
        )
        bar_svgs.append(f"""
        <text x="{bx}" y="{by}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" font-weight="700" letter-spacing="1.4" fill="{THEME['light']}">{label}</text>
        <text x="{bx + bw}" y="{by}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{THEME['muted']}">{solved} / {total}</text>
        <rect x="{bx}" y="{by + 12}" width="{bw}" height="10" rx="5" fill="{THEME['card_border']}" fill-opacity="0.7"/>
        {fill_rect}
        """)

    # Right-side metric tiles
    rank_str = f"#{lc['ranking']:,}" if lc["ranking"] > 0 and lc["ranking"] < 5_000_000 else "Unranked"
    right_tiles = [
        ("STREAK", f"{lc['streak']}d", THEME["chart1"]),
        ("ACTIVE DAYS", str(lc["active_days"]), THEME["chart2"]),
        ("GLOBAL RANK", rank_str, THEME["chart3"]),
    ]
    tile_svgs = []
    tx, tw = 682, 274
    for i, (label, val, col) in enumerate(right_tiles):
        ty = 40 + i * 66
        tile_svgs.append(f"""
        <rect x="{tx}" y="{ty}" width="{tw}" height="54" rx="12" fill="{THEME['card']}" fill-opacity="0.88" stroke="{THEME['card_border']}" stroke-width="1"/>
        <text x="{tx + 18}" y="{ty + 22}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" letter-spacing="1.5" fill="{THEME['muted']}">{esc(label)}</text>
        <text x="{tx + 18}" y="{ty + 43}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="18" font-weight="800" fill="{col}">{esc(val)}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">LeetCode Statistics for {esc(lc['username'])}</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.2}} 50%{{opacity:0.9}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(24px,12px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-22px,-14px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(14px,16px)}} }}
      @keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
      .aur-a {{ animation: driftA 12s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 15s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 10s ease-in-out infinite; }}
      .lc-ring, .lc-bar {{ opacity: 0; animation: fadeIn 1.4s ease-out 0.3s forwards; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 404)}

    <!-- Ring card -->
    <rect x="32" y="34" width="210" height="202" rx="16" fill="{THEME['card']}" fill-opacity="0.86" stroke="{THEME['card_border']}" stroke-width="1"/>
    <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{THEME['card_border']}" stroke-width="14"/>
    {ring_arc}
    <text x="{cx}" y="{cy + 2}" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="30" font-weight="800" fill="{THEME['text']}" filter="url(#glow-{uid})">{total_solved}</text>
    <text x="{cx}" y="{cy + 24}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['muted']}">/ {lc['total_all']} solved</text>
    <text x="{cx}" y="224" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" letter-spacing="1.2" fill="{THEME['subtle']}">@{esc(lc['username'])}</text>

    <!-- Difficulty bars card -->
    <rect x="256" y="34" width="406" height="202" rx="16" fill="{THEME['card']}" fill-opacity="0.86" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="278" y="54" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" letter-spacing="1.6" fill="{THEME['subtle']}">SOLVED BY DIFFICULTY</text>
    {''.join(bar_svgs)}

    <!-- Right tiles -->
    {''.join(tile_svgs)}
  </g>
</svg>
"""


def fetch_or_load_gfg_data(handle: str, refresh: bool = False) -> dict[str, Any]:
    """Fetch live GeeksforGeeks stats via authapi, caching to data/gfg.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "gfg.json"
    raw: dict[str, Any] | None = None

    if refresh or not cache_path.exists():
        url = f"https://authapi.geeksforgeeks.org/api-get/user-profile-info/?handle={handle}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; GitHubProfileBuilder/1.0)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if isinstance(parsed.get("data"), dict):
                    raw = parsed["data"]
                    cache_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"WARN: GFG fetch failed ({exc}); using cache if available.")

    if raw is None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))

    if raw is None:
        return {
            "handle": handle,
            "total_solved": 0,
            "score": 0,
            "potd_solved": 0,
            "longest_streak": 0,
            "current_streak": 0,
            "institute_rank": 0,
            "institute": "",
        }

    return {
        "handle": handle,
        "total_solved": int(raw.get("total_problems_solved", 0) or 0),
        "score": int(raw.get("score", 0) or 0),
        "potd_solved": int(raw.get("pod_correct_submissions_count", 0) or 0),
        "longest_streak": int(raw.get("pod_solved_longest_streak", 0) or 0),
        "current_streak": int(raw.get("pod_solved_current_streak", 0) or 0),
        "institute_rank": int(raw.get("institute_rank", 0) or 0),
        "institute": str(raw.get("institute_name") or ""),
    }


def generate_gfg_svg(gfg: dict[str, Any]) -> str:
    w, h = 1000, 236
    uid = "gfg"

    total_solved = gfg["total_solved"]
    rank_str = f"#{gfg['institute_rank']:,}" if gfg["institute_rank"] > 0 else "Unranked"
    inst_short = "MNNIT-A" if "MNNIT-A" in gfg["institute"] else (gfg["institute"][:18] or "—")

    tiles = [
        ("CODING SCORE", str(gfg["score"]), THEME["chart1"]),
        ("POTD SOLVED", str(gfg["potd_solved"]), THEME["chart2"]),
        ("LONGEST STREAK", f"{gfg['longest_streak']}d", THEME["chart3"]),
        ("CURRENT STREAK", f"{gfg['current_streak']}d", THEME["chart1"]),
        ("INSTITUTE RANK", rank_str, THEME["chart2"]),
        ("INSTITUTE", inst_short, THEME["chart3"]),
    ]
    tile_svgs = []
    tw, th = 222, 82
    gx, gy = 14, 14
    x0, y0 = 266, 30
    for i, (label, val, col) in enumerate(tiles):
        col_i = i % 3
        row_i = i // 3
        tx = x0 + col_i * (tw + gx)
        ty = y0 + row_i * (th + gy)
        tile_svgs.append(f"""
        <rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="14" fill="{THEME['card']}" fill-opacity="0.88" stroke="{THEME['card_border']}" stroke-width="1"/>
        <text x="{tx + 20}" y="{ty + 28}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" letter-spacing="1.5" fill="{THEME['muted']}">{esc(label)}</text>
        <text x="{tx + 20}" y="{ty + 62}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="25" font-weight="800" fill="{col}">{esc(val)}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">GeeksforGeeks Statistics for {esc(gfg['handle'])}</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.2}} 50%{{opacity:0.9}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(24px,12px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-22px,-14px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(14px,16px)}} }}
      .aur-a {{ animation: driftA 12s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 15s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 10s ease-in-out infinite; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 505)}

    <!-- Left total card -->
    <rect x="32" y="30" width="218" height="178" rx="16" fill="{THEME['card']}" fill-opacity="0.86" stroke="{THEME['card_border']}" stroke-width="1"/>
    <circle cx="141" cy="108" r="52" fill="none" stroke="{THEME['chart1']}" stroke-opacity="0.35" stroke-width="8"/>
    <circle cx="141" cy="108" r="52" fill="none" stroke="{THEME['chart1']}" stroke-width="8" stroke-linecap="round" stroke-dasharray="220 327" transform="rotate(-90 141 108)" filter="url(#glow-{uid})"/>
    <text x="141" y="116" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="32" font-weight="800" fill="{THEME['text']}" filter="url(#glow-{uid})">{total_solved}</text>
    <text x="141" y="138" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="{THEME['muted']}">problems solved</text>
    <text x="141" y="191" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" letter-spacing="1.2" fill="{THEME['subtle']}">@{esc(gfg['handle'])}</text>

    <!-- Stat tiles -->
    {''.join(tile_svgs)}
  </g>
</svg>
"""


def fetch_or_load_codeforces_data(handle: str, refresh: bool = False) -> dict[str, Any]:
    """Fetch live Codeforces stats via official public API, caching to data/codeforces.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "codeforces.json"
    raw: dict[str, Any] | None = None

    def _cf_get(endpoint: str) -> dict[str, Any]:
        req = urllib.request.Request(
            f"https://codeforces.com/api/{endpoint}",
            headers={"User-Agent": "Mozilla/5.0 (compatible; GitHubProfileBuilder/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    if refresh or not cache_path.exists():
        try:
            info_res = _cf_get(f"user.info?handles={handle}")
            rating_res = _cf_get(f"user.rating?handle={handle}")
            status_res = _cf_get(f"user.status?handle={handle}")
            if info_res.get("status") == "OK" and info_res.get("result"):
                user = info_res["result"][0]
                contests = rating_res.get("result", []) if rating_res.get("status") == "OK" else []
                subs = status_res.get("result", []) if status_res.get("status") == "OK" else []
                solved_keys = {
                    f"{s['problem'].get('contestId', '')}-{s['problem'].get('index', '')}"
                    for s in subs
                    if s.get("verdict") == "OK" and isinstance(s.get("problem"), dict)
                }
                raw = {
                    "handle": user.get("handle", handle),
                    "rating": int(user.get("rating", 0) or 0),
                    "max_rating": int(user.get("maxRating", 0) or 0),
                    "rank": str(user.get("rank") or "Unrated").title(),
                    "max_rank": str(user.get("maxRank") or "Unrated").title(),
                    "contribution": int(user.get("contribution", 0) or 0),
                    "contests": len(contests),
                    "submissions": len(subs),
                    "solved": len(solved_keys),
                }
                cache_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, KeyError) as exc:
            print(f"WARN: Codeforces fetch failed ({exc}); using cache if available.")

    if raw is None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))

    if raw is None:
        return {
            "handle": handle,
            "rating": 0,
            "max_rating": 0,
            "rank": "Unrated",
            "max_rank": "Unrated",
            "contribution": 0,
            "contests": 0,
            "submissions": 0,
            "solved": 0,
        }
    return raw


def generate_codeforces_svg(cf: dict[str, Any]) -> str:
    w, h = 1000, 236
    uid = "cf"

    rating_display = str(cf["rating"]) if cf["rating"] > 0 else "—"
    max_rating_display = str(cf["max_rating"]) if cf["max_rating"] > 0 else "—"

    tiles = [
        ("MAX RATING", max_rating_display, THEME["chart1"]),
        ("MAX RANK", cf["max_rank"], THEME["chart2"]),
        ("PROBLEMS SOLVED", str(cf["solved"]), THEME["chart3"]),
        ("CONTESTS", str(cf["contests"]), THEME["chart1"]),
        ("SUBMISSIONS", str(cf["submissions"]), THEME["chart2"]),
        ("CONTRIBUTION", str(cf["contribution"]), THEME["chart3"]),
    ]
    tile_svgs = []
    tw, th = 222, 82
    gx, gy = 14, 14
    x0, y0 = 266, 30
    for i, (label, val, col) in enumerate(tiles):
        col_i = i % 3
        row_i = i // 3
        tx = x0 + col_i * (tw + gx)
        ty = y0 + row_i * (th + gy)
        tile_svgs.append(f"""
        <rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="14" fill="{THEME['card']}" fill-opacity="0.88" stroke="{THEME['card_border']}" stroke-width="1"/>
        <text x="{tx + 20}" y="{ty + 28}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" letter-spacing="1.5" fill="{THEME['muted']}">{esc(label)}</text>
        <text x="{tx + 20}" y="{ty + 62}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="25" font-weight="800" fill="{col}">{esc(val)}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-{uid}">
  <title id="t-{uid}">Codeforces Statistics for {esc(cf['handle'])}</title>
  <defs>
    {_dreamy_bg_defs(uid)}
    <clipPath id="cardClip-{uid}"><rect width="{w}" height="{h}" rx="20"/></clipPath>
    <style>
      @keyframes twinkle {{ 0%,100%{{opacity:0.2}} 50%{{opacity:0.9}} }}
      @keyframes driftA {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(24px,12px)}} }}
      @keyframes driftB {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(-22px,-14px)}} }}
      @keyframes driftC {{ 0%,100%{{transform:translate(0,0)}} 50%{{transform:translate(14px,16px)}} }}
      .aur-a {{ animation: driftA 12s ease-in-out infinite; }}
      .aur-b {{ animation: driftB 15s ease-in-out infinite; }}
      .aur-c {{ animation: driftC 10s ease-in-out infinite; }}
    </style>
  </defs>
  <g clip-path="url(#cardClip-{uid})">
    {_dreamy_bg_layers(uid, w, h, 606)}

    <!-- Left rating card -->
    <rect x="32" y="30" width="218" height="178" rx="16" fill="{THEME['card']}" fill-opacity="0.86" stroke="{THEME['card_border']}" stroke-width="1"/>
    <text x="141" y="64" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" letter-spacing="1.6" fill="{THEME['muted']}">CURRENT RATING</text>
    <text x="141" y="114" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="36" font-weight="800" fill="{THEME['text']}" filter="url(#glow-{uid})">{esc(rating_display)}</text>
    <rect x="81" y="132" width="120" height="24" rx="12" fill="{THEME['chart3']}" fill-opacity="0.16" stroke="{THEME['chart3']}" stroke-opacity="0.55" stroke-width="1"/>
    <text x="141" y="148" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="700" fill="{THEME['light']}">{esc(cf['rank'])}</text>
    <text x="141" y="191" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" letter-spacing="1.2" fill="{THEME['subtle']}">@{esc(cf['handle'])}</text>

    <!-- Stat tiles -->
    {''.join(tile_svgs)}
  </g>
</svg>
"""


def generate_footer_svg(name: str) -> str:
    w, h = 1000, 76
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t-foot">
  <title id="t-foot">Footer — {esc(name)}</title>
  <defs>
    <linearGradient id="fg" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{THEME['bg0']}"/>
      <stop offset="50%" stop-color="{THEME['bg2']}"/>
      <stop offset="100%" stop-color="{THEME['bg0']}"/>
    </linearGradient>
  </defs>
  <rect width="{w}" height="{h}" rx="16" fill="url(#fg)" stroke="{THEME['card_border']}" stroke-width="1"/>
  <text x="500" y="34" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12.5" letter-spacing="2" fill="{THEME['light']}">{esc(name.upper())} · {esc(PROFILE['username'])}</text>
  <text x="500" y="55" text-anchor="middle" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="11.5" fill="{THEME['subtle']}">Auto-updated every 15 min from GitHub, LeetCode, GFG &amp; Codeforces APIs</text>
</svg>
"""


def write_readme(out_dir: Path, name: str) -> None:
    content = f"""<div align="center">

<img src="assets/hero.svg" width="100%" alt="{esc(name)} animated lavender hero banner with dotted portrait" />

<br />

[![GitHub](https://img.shields.io/badge/GitHub-hargunsingh--23-c4b5fd?style=for-the-badge&logo=github&logoColor=19112c)](https://github.com/hargunsingh-23)
[![LeetCode](https://img.shields.io/badge/LeetCode-hargunsingh--23-a78bfa?style=for-the-badge&logo=leetcode&logoColor=19112c)](https://leetcode.com/u/hargunsingh-23/)
[![GeeksforGeeks](https://img.shields.io/badge/GeeksforGeeks-singhharaotf-8b5cf6?style=for-the-badge&logo=geeksforgeeks&logoColor=19112c)](https://www.geeksforgeeks.org/profile/singhharaotf)
[![Codeforces](https://img.shields.io/badge/Codeforces-hargunsingh--23-7c3aed?style=for-the-badge&logo=codeforces&logoColor=ffffff)](https://codeforces.com/profile/hargunsingh-23)

<br />

<img src="assets/header-about.svg" width="100%" alt="About Me and Featured Repositories" />

<img src="assets/about.svg" width="100%" alt="Swinging ID card and top public repositories for {esc(name)}" />

<img src="assets/divider.svg" width="100%" alt="Divider" />

<img src="assets/header-stats.svg" width="100%" alt="GitHub Stats section header" />

<img src="assets/stats.svg" width="100%" alt="GitHub stats, 30-day charts, language bytes and stars for {esc(name)}" />

<img src="assets/divider.svg" width="100%" alt="Divider" />

<img src="assets/header-leetcode.svg" width="100%" alt="LeetCode Stats section header" />

<img src="assets/leetcode.svg" width="100%" alt="LeetCode stats for {esc(name)}" />

<img src="assets/divider.svg" width="100%" alt="Divider" />

<img src="assets/header-gfg.svg" width="100%" alt="GeeksforGeeks Stats section header" />

<img src="assets/gfg.svg" width="100%" alt="GeeksforGeeks stats for {esc(name)}" />

<img src="assets/divider.svg" width="100%" alt="Divider" />

<img src="assets/header-codeforces.svg" width="100%" alt="Codeforces Stats section header" />

<img src="assets/codeforces.svg" width="100%" alt="Codeforces stats for {esc(name)}" />

<br />

<img src="assets/footer.svg" width="100%" alt="Profile footer" />

</div>
"""
    (out_dir / "README.md").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build animated GitHub profile README SVGs.")
    parser.add_argument("--refresh", action="store_true", help="Refetch live GitHub, LeetCode, GFG, and Codeforces API data.")
    parser.add_argument("--name", default=PROFILE["name"], help="Override display name for layout testing.")
    parser.add_argument("--role", default=PROFILE["role"], help="Override role line for layout testing.")
    parser.add_argument("--out-dir", default=str(ROOT), help="Output root directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    data = fetch_or_load_github_data(PROFILE["username"], refresh=args.refresh)
    lc_data = fetch_or_load_leetcode_data(PROFILE["leetcode_username"], refresh=args.refresh)
    gfg_data = fetch_or_load_gfg_data(PROFILE["gfg_handle"], refresh=args.refresh)
    cf_data = fetch_or_load_codeforces_data(PROFILE["cf_handle"], refresh=args.refresh)
    portrait = build_portrait_assets(assets_dir)

    (assets_dir / "hero.svg").write_text(
        generate_hero_svg(portrait, args.name, args.role, PROFILE["extra"], PROFILE["tagline"], PROFILE["phrases"]),
        encoding="utf-8",
    )
    (assets_dir / "header-about.svg").write_text(
        generate_header_svg("habt", "About & Projects", "Public repositories sorted by stars & recency"),
        encoding="utf-8",
    )
    (assets_dir / "about.svg").write_text(
        generate_about_svg(portrait, data, args.name, args.role, PROFILE["extra"]),
        encoding="utf-8",
    )
    (assets_dir / "divider.svg").write_text(generate_divider_svg(), encoding="utf-8")
    (assets_dir / "header-stats.svg").write_text(
        generate_header_svg("hsts", "GitHub Stats", "Live metrics, 30-day activity, and language breakdown"),
        encoding="utf-8",
    )
    (assets_dir / "stats.svg").write_text(generate_stats_svg(data), encoding="utf-8")
    (assets_dir / "header-leetcode.svg").write_text(
        generate_header_svg("hlc", "LeetCode Stats", "Live problem solving progress · auto-updated every 15 min"),
        encoding="utf-8",
    )
    (assets_dir / "leetcode.svg").write_text(generate_leetcode_svg(lc_data), encoding="utf-8")
    (assets_dir / "header-gfg.svg").write_text(
        generate_header_svg("hgfg", "GeeksforGeeks Stats", "Live problem solving progress · auto-updated every 15 min"),
        encoding="utf-8",
    )
    (assets_dir / "gfg.svg").write_text(generate_gfg_svg(gfg_data), encoding="utf-8")
    (assets_dir / "header-codeforces.svg").write_text(
        generate_header_svg("hcf", "Codeforces Stats", "Live competitive programming progress · auto-updated every 15 min"),
        encoding="utf-8",
    )
    (assets_dir / "codeforces.svg").write_text(generate_codeforces_svg(cf_data), encoding="utf-8")
    (assets_dir / "footer.svg").write_text(generate_footer_svg(args.name), encoding="utf-8")

    write_readme(out_dir, args.name)
    print(
        f"BUILT_OK out={out_dir} intro_dots={len(portrait['intro_dots'])} "
        f"repos={len(data['top_repos'])} lc_solved={lc_data['total_solved']} "
        f"gfg_solved={gfg_data['total_solved']} cf_solved={cf_data['solved']}"
    )


if __name__ == "__main__":
    main()
