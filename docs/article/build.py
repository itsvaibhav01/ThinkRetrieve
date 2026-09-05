#!/usr/bin/env python3
"""Build the hosted article from README.md.

Run from any directory with:

    python docs/article/build.py

Requires the small build-only dependency ``Markdown``. The generated
``index.html`` is committed so GitHub Pages does not need a Python build step.
"""

from __future__ import annotations

from pathlib import Path

import markdown


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "README.md"
OUTPUT = HERE / "index.html"

CANONICAL = "https://itsvaibhav01.github.io/ThinkRetrieve/article/"
DESCRIPTION = (
    "Why reasoning-aware retrieval helped a small local model recall the right "
    "private procedure and dispatch the correct tool route."
)


def build() -> None:
    renderer = markdown.Markdown(
        extensions=["extra", "sane_lists", "toc"],
        extension_configs={"toc": {"permalink": False}},
        output_format="html5",
    )
    body = renderer.convert(SOURCE.read_text(encoding="utf-8"))
    template = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Your RAG Agent May Be Searching Too Early · ThinkRetrieve</title>
  <meta name="description" content="__DESCRIPTION__">
  <meta name="author" content="Vaibhav Singh">
  <meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1">
  <link rel="sitemap" type="application/xml" href="../sitemap.xml">
  <link rel="alternate" type="text/markdown" href="README.md" title="Article in Markdown">
  <link rel="canonical" href="__CANONICAL__">
  <meta property="og:type" content="article">
  <meta property="og:site_name" content="ThinkRetrieve">
  <meta property="og:title" content="Your RAG Agent May Be Searching Too Early">
  <meta property="og:description" content="__DESCRIPTION__">
  <meta property="og:url" content="__CANONICAL__">
  <meta property="og:image" content="https://itsvaibhav01.github.io/ThinkRetrieve/article/assets/accuracy-by-method.png">
  <meta property="og:image:width" content="1400">
  <meta property="og:image:height" content="780">
  <meta property="og:image:alt" content="Accuracy comparison on a six-case exploratory screen">
  <meta property="article:published_time" content="2026-08-15">
  <meta property="article:modified_time" content="2026-09-05">
  <meta property="article:author" content="Vaibhav Singh">
  <meta property="article:tag" content="retrieval-augmented generation">
  <meta property="article:tag" content="AI agents">
  <meta property="article:tag" content="reasoning models">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="Your RAG Agent May Be Searching Too Early">
  <meta name="twitter:description" content="A local 9B model went from 0/6 to 5/6 in a tiny exploratory screen when retrieval waited for its diagnosis.">
  <meta name="twitter:image" content="https://itsvaibhav01.github.io/ThinkRetrieve/article/assets/accuracy-by-method.png">
  <meta name="twitter:image:alt" content="Accuracy comparison on a six-case exploratory screen">
  <meta name="theme-color" content="#faf9f6">
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "TechArticle",
    "headline": "Your RAG Agent May Be Searching Too Early",
    "description": "__DESCRIPTION__",
    "author": {"@type": "Person", "name": "Vaibhav Singh"},
    "datePublished": "2026-08-15",
    "dateModified": "2026-09-05",
    "inLanguage": "en",
    "mainEntityOfPage": "__CANONICAL__",
    "image": "https://itsvaibhav01.github.io/ThinkRetrieve/article/assets/accuracy-by-method.png",
    "about": ["retrieval-augmented generation", "AI agents", "reasoning models", "procedural memory"],
    "isBasedOn": {"@id": "https://doi.org/10.48550/arXiv.2608.10928", "@type": "ScholarlyArticle", "name": "ThinkRetrieve: Retrieval-Augmented Reasoning Traces for Test-Time Scaling"},
    "citation": "https://doi.org/10.48550/arXiv.2608.10928"
  }
  </script>
  <style>
    :root {
      color-scheme: light;
      --page: #faf9f6;
      --paper: #ffffff;
      --ink: #121722;
      --ink-2: #3f4857;
      --muted: #737b87;
      --line: #e3e1da;
      --soft: #f2f0ea;
      --blue: #2a78d6;
      --blue-2: #185ba9;
      --blue-soft: #eaf2fd;
      --orange: #dd6b3f;
      --green: #16833e;
      --code: #151b26;
      --shadow: 0 18px 55px rgba(21, 31, 47, .10);
      --sans: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
      --serif: ui-serif, Georgia, Cambria, "Times New Roman", serif;
      --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        color-scheme: dark;
        --page: #0e1117;
        --paper: #151a22;
        --ink: #f4f6f9;
        --ink-2: #c2c8d0;
        --muted: #929aa7;
        --line: #2b323d;
        --soft: #1c222c;
        --blue: #67a7ef;
        --blue-2: #8abcf3;
        --blue-soft: #182c44;
        --orange: #f08a62;
        --green: #64c782;
        --code: #090c11;
        --shadow: 0 18px 55px rgba(0, 0, 0, .32);
      }
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      background: var(--page);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 18px;
      line-height: 1.75;
      -webkit-font-smoothing: antialiased;
    }
    .progress {
      position: fixed; inset: 0 auto auto 0; z-index: 100;
      width: 0; height: 3px; background: var(--blue);
    }
    .topbar {
      position: sticky; top: 0; z-index: 50;
      border-bottom: 1px solid color-mix(in srgb, var(--line) 82%, transparent);
      background: color-mix(in srgb, var(--page) 88%, transparent);
      backdrop-filter: blur(16px);
    }
    .nav {
      width: min(1180px, calc(100% - 36px)); margin: auto;
      min-height: 64px; display: flex; align-items: center;
      justify-content: space-between; gap: 20px;
    }
    .brand { color: var(--ink); font-weight: 850; letter-spacing: -.025em; text-decoration: none; }
    .brand span { color: var(--blue); }
    .navlinks { display: flex; align-items: center; gap: 22px; font-size: 14px; font-weight: 650; }
    .navlinks a { color: var(--ink-2); text-decoration: none; }
    .navlinks a:hover { color: var(--blue); }
    .navlinks .github {
      background: var(--ink); color: var(--page); padding: 8px 14px;
      border-radius: 999px;
    }
    .layout { width: min(1180px, calc(100% - 36px)); margin: 0 auto; }
    main {
      width: min(820px, 100%); margin: 0 auto;
      padding: 64px 0 96px;
    }
    main > p:first-child { margin: 0 0 50px; }
    main > p:first-child img {
      width: min(900px, 100%); border-radius: 18px;
      box-shadow: var(--shadow); background: #fff;
    }
    h1 {
      font-size: clamp(2.7rem, 8vw, 5.2rem);
      line-height: .99; letter-spacing: -.055em;
      max-width: 1050px; margin: 0 auto 24px;
      text-wrap: balance;
    }
    h1 + p {
      font-family: var(--serif); font-size: clamp(1.2rem, 2.6vw, 1.55rem);
      line-height: 1.5; color: var(--ink-2); margin: 0 auto 10px;
      max-width: 760px;
    }
    h1 + p + p {
      color: var(--blue); font-family: var(--mono); font-size: 13px;
      letter-spacing: .055em; text-transform: uppercase; font-weight: 700;
    }
    h2 {
      font-size: clamp(1.75rem, 4vw, 2.35rem); line-height: 1.17;
      letter-spacing: -.035em; margin: 82px 0 22px;
      padding-top: 8px; text-wrap: balance;
    }
    h3 { font-size: 1.28rem; margin-top: 42px; }
    p { margin: 0 0 24px; }
    a { color: var(--blue-2); text-decoration-thickness: 1px; text-underline-offset: 3px; }
    a:hover { color: var(--blue); }
    strong { font-weight: 750; }
    hr { border: 0; border-top: 1px solid var(--line); margin: 54px 0; }
    blockquote {
      margin: 42px -54px; padding: 30px 38px;
      border: 1px solid color-mix(in srgb, var(--blue) 34%, var(--line));
      border-left: 5px solid var(--blue); border-radius: 16px;
      background: var(--blue-soft); box-shadow: 0 10px 30px rgba(42,120,214,.08);
      font-family: var(--serif); font-size: 1.25rem; line-height: 1.55;
    }
    blockquote p:last-child { margin-bottom: 0; }
    ul, ol { padding-left: 1.35em; margin: 0 0 28px; }
    li { margin: 8px 0; padding-left: 5px; }
    code {
      font-family: var(--mono); font-size: .86em;
      background: var(--soft); border: 1px solid var(--line);
      border-radius: 5px; padding: 2px 6px;
    }
    pre {
      margin: 30px 0; padding: 24px 26px; overflow-x: auto;
      border: 1px solid #2d3542; border-radius: 14px;
      background: var(--code); color: #e8edf4; box-shadow: var(--shadow);
      line-height: 1.6; font-size: 14px;
    }
    pre code { padding: 0; border: 0; background: transparent; color: inherit; }
    table {
      display: table; width: 100%; margin: 30px 0 38px;
      border-collapse: separate; border-spacing: 0;
      border: 1px solid var(--line); border-radius: 12px;
      overflow: hidden; font-size: 15px;
    }
    th, td { padding: 13px 15px; border-bottom: 1px solid var(--line); text-align: left; }
    th { background: var(--soft); font-size: 13px; letter-spacing: .02em; }
    tr:last-child td { border-bottom: 0; }
    td:not(:first-child), th:not(:first-child) { text-align: right; }
    main img { max-width: 100%; height: auto; }
    main p[align="center"]:has(img) {
      width: min(1120px, calc(100vw - 38px));
      margin-left: 50%; transform: translateX(-50%);
      margin-top: 46px; margin-bottom: 54px;
    }
    main p[align="center"]:has(img) img {
      border-radius: 18px; box-shadow: var(--shadow);
    }
    .share {
      margin: 72px 0 0; padding: 26px; border: 1px solid var(--line);
      border-radius: 16px; background: var(--paper);
      display: flex; align-items: center; justify-content: space-between;
      gap: 18px; flex-wrap: wrap;
    }
    .share strong { font-size: 16px; }
    .sharelinks { display: flex; gap: 10px; flex-wrap: wrap; }
    .sharelinks a {
      font-size: 13px; font-weight: 700; text-decoration: none;
      color: var(--ink); border: 1px solid var(--line); border-radius: 999px;
      padding: 7px 12px; background: var(--soft);
    }
    footer {
      border-top: 1px solid var(--line); color: var(--muted);
      padding: 34px 0 50px; font-size: 14px;
    }
    .foot { display: flex; justify-content: space-between; gap: 20px; flex-wrap: wrap; }
    .foot a { color: var(--ink-2); }
    @media (max-width: 760px) {
      body { font-size: 17px; }
      main { padding-top: 40px; }
      .navlinks a:not(.github) { display: none; }
      blockquote { margin: 34px 0; padding: 24px; }
      table { display: block; overflow-x: auto; white-space: nowrap; }
      h2 { margin-top: 64px; }
    }
    @media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
  </style>
</head>
<body>
  <div class="progress" id="progress" aria-hidden="true"></div>
  <header class="topbar">
    <nav class="nav" aria-label="Primary navigation">
      <a class="brand" href="../"><span>Think</span>Retrieve</a>
      <div class="navlinks">
        <a href="https://github.com/itsvaibhav01/ThinkRetrieve/blob/main/thinkretrieve/TUTORIAL.md">Tutorial</a>
        <a href="../paper/">Paper</a>
        <a class="github" href="https://github.com/itsvaibhav01/ThinkRetrieve">View on GitHub ↗</a>
      </div>
    </nav>
  </header>
  <div class="layout">
    <main id="article">__BODY__
      <aside class="share" aria-label="Share this article">
        <strong>Useful? Share the experiment.</strong>
        <div class="sharelinks">
          <a href="https://twitter.com/intent/tweet?text=Your%20RAG%20agent%20may%20be%20searching%20too%20early&url=__CANONICAL__">Share on X</a>
          <a href="https://www.linkedin.com/sharing/share-offsite/?url=__CANONICAL__">Share on LinkedIn</a>
          <a href="https://news.ycombinator.com/submitlink?u=__CANONICAL__&t=Your%20RAG%20Agent%20May%20Be%20Searching%20Too%20Early">Submit to HN</a>
        </div>
      </aside>
    </main>
  </div>
  <footer>
    <div class="layout foot">
      <span>ThinkRetrieve · retrieval-augmented reasoning traces</span>
      <span><a href="../">Project</a> · <a href="https://github.com/itsvaibhav01/ThinkRetrieve">Source</a> · <a href="../paper/#citation">Cite</a> · <a href="README.md">Markdown</a></span>
    </div>
  </footer>
  <script>
    (function () {
      var bar = document.getElementById("progress");
      function update() {
        var root = document.documentElement;
        var max = root.scrollHeight - root.clientHeight;
        bar.style.width = (max > 0 ? (root.scrollTop / max) * 100 : 0) + "%";
      }
      document.addEventListener("scroll", update, {passive: true});
      update();
    }());
  </script>
</body>
</html>'''
    page = (
        template.replace("__DESCRIPTION__", DESCRIPTION)
        .replace("__CANONICAL__", CANONICAL)
        .replace("__BODY__", body)
    )
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    build()
