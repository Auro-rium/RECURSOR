"""Stage the public RECURSOR reports in the existing Vercel project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    ("day1.html", "Day 1 · GPU verification", "artifacts/day1-report.html"),
    ("day2.html", "Day 2 · Kernel Arena", "artifacts/day2-report.html"),
)

STYLE = """<style>
.recursor-site-nav{position:relative;z-index:20;background:#192129;border-bottom:1px solid #536168;
 display:flex;flex-wrap:wrap;align-items:center;gap:8px 20px;padding:12px max(20px, calc((100vw - 1380px)/2));
 font:600 14px/1.5 system-ui,sans-serif;color:#eaf1e8;white-space:normal}
.recursor-site-nav a{color:#aebbc1;text-decoration:none;padding:5px 8px;border-radius:5px}
.recursor-site-nav a:hover,.recursor-site-nav a[aria-current=page]{background:#33433c;color:#c0f575}
.recursor-site-nav strong{letter-spacing:.06em;color:#c0f575;margin-right:8px}
</style>"""


def stage(root: Path = ROOT) -> Path:
    destination = root / "artifacts/vercel-day1"
    destination.mkdir(parents=True, exist_ok=True)
    # Roadmap is a private local document. Remove any prior staged copy.
    (destination / "plan.html").unlink(missing_ok=True)
    for filename, _, source in PAGES:
        html = (root / source).read_text(encoding="utf-8")
        links = "".join(f'<a href="/{name}"{" aria-current=\"page\"" if name == filename else ""}>{label}</a>'
                        for name, label, _ in PAGES)
        navigation = f'<div class="recursor-site-nav" role="navigation" aria-label="RECURSOR research reports"><strong>RECURSOR</strong>{links}</div>'
        if "</head>" not in html or "<body>" not in html:
            raise ValueError(f"Expected a standalone HTML document: {source}")
        output = html.replace("</head>", STYLE + "</head>", 1).replace("<body>", "<body>" + navigation, 1)
        (destination / filename).write_text(output, encoding="utf-8")
        if filename == "day1.html":
            (destination / "index.html").write_text(output, encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(stage())
