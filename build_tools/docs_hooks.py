# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Rewrite GitHub-relative asset paths so the built site serves same-origin assets.

Docs pages embed images and videos with the path form that renders on GitHub: one ``../``
per directory below ``docs/`` (``docs/community/wechat.md`` uses
``../assets/``, ``docs/blog/2026/post.md`` would use ``../../assets/``). Under
``use_directory_urls`` the built site serves those pages deeper than their
source directories, where the same relative paths would escape the site root.
This hook derives the source prefix from each page's own source directory and
rewrites it to the depth of the page's site URL, keeping a single copy of
every file under ``docs/assets/`` while GitHub and the built site both render
it.
"""

from __future__ import annotations

import posixpath


def on_page_content(html: str, page, config, **kwargs) -> str:
    """Rewrite ``src``, ``poster`` and ``href`` of raw HTML tags to the page's site depth."""
    src_dir = posixpath.dirname(page.file.src_uri)
    src_up = "../" * (len(src_dir.split("/")) if src_dir else 0)
    url_up = "../" * page.url.count("/")
    for attr in ("src", "poster", "href"):
        html = html.replace(f' {attr}="{src_up}assets/', f' {attr}="{url_up}assets/')
    return html
