from __future__ import annotations

from screener.report_theme import THEME_CSS, chart_scripts

_VIEWPORT_META = (
    '\n  <meta name="viewport" content="width=device-width, initial-scale=1">'
)


def html_page(
    title: str,
    css: str,
    body: str,
    *,
    head_extra: str = "",
    viewport: bool = True,
    charts: bool = False,
) -> str:
    viewport_meta = _VIEWPORT_META if viewport else ""
    head_block = f"\n  {head_extra}" if head_extra else ""
    scripts = f"\n{chart_scripts()}" if charts else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">{viewport_meta}
  <title>{title}</title>{head_block}
  <style>
{THEME_CSS}
{css}
  </style>
</head>
<body>
{body}{scripts}
</body>
</html>
"""


__all__ = ["html_page"]
