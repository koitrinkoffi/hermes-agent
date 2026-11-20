"""The page-agent engine for plugin pipelines that script a site in Python (Leboncoin and SeLoger favorites).

They were written against the legacy functions (browser_navigate / browser_eval / browser_find returning
JSON strings); ``Session`` answers in that shape so their parsing stays as it is. Each session works in a
tab of its own and closes it when released.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from tools.browser_pa.engine import BrowserActionError, engine

# The centre of the first visible element holding the text, in CSS pixels (plain text has no ref).
_TEXT_BOX_JS = """((text) => {
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    if (!node.textContent.includes(text)) continue;
    const el = node.parentElement;
    el.scrollIntoView({block: "center"});
    const box = el.getBoundingClientRect();
    if (box.width && box.height) return {x: box.x + box.width / 2, y: box.y + box.height / 2};
  }
  return null;
})(%s)"""


class Session:
    def __init__(self, task: str):
        self.task = task

    def navigate(self, url: str) -> str:
        page = engine().navigate(self.task, url)
        return json.dumps({"success": True, "url": page.get("url"), "title": page.get("title")}, ensure_ascii=False)

    def eval_js(self, expression: str) -> str:
        return json.dumps({"success": True, "result": engine().eval_page(self.task, expression)},
                          ensure_ascii=False, default=str)

    def scroll(self, direction: str = "down") -> str:
        engine().scroll(self.task, direction)
        return json.dumps({"success": True})

    def find(self, by: str = "text", value: str = "", name: Optional[str] = None, action: Optional[str] = None,
             **_: Any) -> str:
        """Find (and click) the first element whose line in browser_find carries the label and, by="role",
        the role; by="text" falls back to the plain text on the page, which has no ref."""
        e = engine()
        label = (name or value) if by == "role" else value
        role = re.escape(value) + r"\b[^\n]*" if by == "role" else ""
        try:
            found = e.find(self.task, label).get("text") or ""
            hit = re.search(r"\[(r\d+)\] " + role + r"[^\n]*" + re.escape(label), found)
            if hit is not None:
                if action == "click":
                    e.click(self.task, hit.group(1))
                return json.dumps({"success": True, "ref": hit.group(1)})
            box = e.eval_page(self.task, _TEXT_BOX_JS % json.dumps(label)) if by == "text" else None
            if not isinstance(box, dict):
                return json.dumps({"success": False, "error": f"no element labelled {label!r}"}, ensure_ascii=False)
            if action == "click":
                scale = e._need_tab(self.task).shot_scale  # click x/y are screenshot pixels
                e.click(self.task, x=box["x"] * scale, y=box["y"] * scale)
            return json.dumps({"success": True})
        except BrowserActionError as exc:
            return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    def release(self) -> None:
        engine().release(self.task)
