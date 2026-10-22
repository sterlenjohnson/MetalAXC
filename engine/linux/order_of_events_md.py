#!/usr/bin/env python3
"""Generate ORDER_OF_EVENTS.md - the agent-readable twin of ORDER_OF_EVENTS.html.

The HTML next to this file is the human report. This markdown is the same
record for agents: the event timeline, every measured table, the innovations
ledger, the rejected ideas, the instrument hooks, the open items and the
provenance, in plain greppable markdown. The chart numbers come from the
generator's own chart arguments, never from scraping SVG geometry, so the two
files cannot drift apart.

Run:
    python3 engine/linux/order_of_events.py
    python3 engine/linux/order_of_events_md.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CHARTS = []
VOID = {"br", "img", "meta", "link", "hr", "input"}
SKIP = {"style", "script", "title", "head", "meta", "link"}


# ---------------------------------------------------------------- capture ----

def _record(kind, title, cats, series, unit="tok/s", sub=None, note=None):
    CHARTS.append({
        "kind": kind,
        "title": " ".join(str(title).split()),
        "cats": [str(c) for c in cats],
        "series": [(str(s[0]), list(s[2])) for s in series],
        "unit": unit,
        "sub": [str(x) for x in sub] if sub else None,
        "note": note,
    })


def capture_charts():
    """Run order_of_events.py with its chart builders instrumented."""
    import plot_linux_vs_macos as plm

    for name, kind in (("panel", "bars"), ("line_panel", "line"), ("plot_line", "line")):
        orig = getattr(plm, name)

        def wrapper(c, x0, y0, w, h, title, cats, series,
                    orig=orig, kind=kind, **kw):
            _record(kind, title, cats, series, unit=kw.get("unit", "tok/s"),
                    sub=kw.get("sub"), note=kw.get("note"))
            return orig(c, x0, y0, w, h, title, cats, series, **kw)

        setattr(plm, name, wrapper)

    src = open(os.path.join(HERE, "order_of_events.py")).read()
    marker = ('def hbars(c, x0, y0, w, h, title, cats, series, *, '
              'unit="tok/s", sub=None, xmax=None):')
    if marker not in src:
        raise SystemExit("hbars signature changed - update order_of_events_md.py")
    hook = ('\n    _record("bars", title, cats, series, unit=unit, sub=sub)')
    src = src.replace(marker, marker + hook, 1)

    ns = {"__name__": "__ooe__", "__file__": os.path.join(HERE, "order_of_events.py"),
          "_record": _record}
    exec(compile(src, os.path.join(HERE, "order_of_events.py"), "exec"), ns)


# ------------------------------------------------------------------- dom -----

class Node:
    __slots__ = ("tag", "attrs", "kids", "text")

    def __init__(self, tag, attrs=None, text=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.kids = []
        self.text = text

    def cls(self):
        return self.attrs.get("class", "")

    def texts(self):
        if self.tag is None:
            return [self.text]
        out = []
        for k in self.kids:
            out.extend(k.texts())
        return out

    def find_all(self, tag):
        out = []
        if self.tag == tag:
            out.append(self)
        for k in self.kids:
            out.extend(k.find_all(tag))
        return out


def parse(source):
    from html.parser import HTMLParser

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.root = Node("root")
            self.stack = [self.root]
            self.mute = 0

        def handle_starttag(self, tag, attrs):
            if tag in ("style", "script", "title"):
                self.mute += 1
            node = Node(tag, dict(attrs))
            self.stack[-1].kids.append(node)
            if tag not in VOID:
                self.stack.append(node)

        def handle_startendtag(self, tag, attrs):
            self.stack[-1].kids.append(Node(tag, dict(attrs)))

        def handle_endtag(self, tag):
            if tag in ("style", "script", "title") and self.mute:
                self.mute -= 1
            for i in range(len(self.stack) - 1, 0, -1):
                if self.stack[i].tag == tag:
                    del self.stack[i:]
                    return

        def handle_data(self, data):
            if self.mute:
                return
            self.stack[-1].kids.append(Node(None, text=data))

    p = P()
    p.feed(source)
    return p.root


# -------------------------------------------------------------- rendering ----

def fmt(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return "%.2f" % v


def esc(s):
    return str(s).replace("|", "\\|")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def fact_line(node):
    """A kit fact row reads "<b>Key</b>value" in the HTML."""
    parts = []
    for k in node.kids:
        if k.tag is None:
            parts.append(k.text)
        elif k.tag in ("b", "strong"):
            parts.append("**" + norm(inline(k)) + "** - ")
        else:
            parts.append(inline(k))
    return "".join(parts)


def inline(node):
    out = []
    for k in node.kids:
        if k.tag is None:
            out.append(k.text)
        elif k.tag == "br":
            out.append(" / ")
        elif k.tag in ("b", "strong"):
            out.append("**" + norm(inline(k)) + "**")
        elif k.tag in ("i", "em"):
            out.append("*" + norm(inline(k)) + "*")
        elif k.tag == "code":
            out.append("`" + norm(inline(k)) + "`")
        elif k.tag == "a":
            out.append("[" + norm(inline(k)) + "](" + k.attrs.get("href", "") + ")")
        else:
            out.append(inline(k))
    return "".join(out)


class Md:
    def __init__(self):
        self.lines = []

    def emit(self, s=""):
        self.lines.append(s)

    def table(self, node):
        rows = []
        head = []
        for t in node.find_all("table"):
            thead = t.find_all("thead")
            if thead:
                for tr in thead[0].find_all("tr"):
                    head = [norm(inline(c)) for c in tr.kids if c.tag in ("th", "td")]
            for body in t.find_all("tbody"):
                for tr in body.find_all("tr"):
                    rows.append([norm(inline(c)) for c in tr.kids if c.tag in ("td", "th")])
            break
        if not head and not rows:
            return
        width = max(len(r) for r in ([head] + rows)) if (head or rows) else 0
        head += [""] * (width - len(head))
        self.emit("| " + " | ".join(esc(h) for h in head) + " |")
        self.emit("|" + "---|" * width)
        for r in rows:
            r = r + [""] * (width - len(r))
            self.emit("| " + " | ".join(esc(c) for c in r) + " |")
        self.emit()

    def emit_chart(self, c):
        self.emit("**" + c["title"] + "** (" + c["unit"] + ")")
        self.emit()
        self.emit("| series | " + " | ".join(esc(x) for x in c["cats"]) + " |")
        self.emit("|" + "---|" * (len(c["cats"]) + 1))
        for name, vals in c["series"]:
            self.emit("| " + esc(name) + " | "
                      + " | ".join(esc(fmt(v)) for v in vals) + " |")
        if c["sub"] and any(x for x in c["sub"]) and c["sub"] != c["cats"]:
            self.emit("| change | " + " | ".join(esc(x) for x in c["sub"]) + " |")
        self.emit()
        if c["note"]:
            self.emit("*" + c["note"] + "*")
            self.emit()

    def chart_tables(self, svg_node):
        """Every figure panel is a chart the generator drew from its own data."""
        seen = [norm(t) for t in svg_node.texts()]
        index = {}
        for spec in CHARTS:
            index.setdefault(spec["title"], []).append(spec)
        emitted = False
        for t in seen:
            queue = index.get(t)
            if queue:
                self.emit_chart(queue.pop(0))
                emitted = True
        return emitted

    def walk(self, node):
        kids = [k for k in node.kids if not (k.tag is None and not k.text.strip())]
        for i, k in enumerate(kids):
            nxt = kids[i + 1] if i + 1 < len(kids) else None
            tag, cls = k.tag, k.cls()

            if tag is None or tag in SKIP:
                continue
            if tag == "svg":
                continue
            if tag == "div" and "figure" in cls:
                svgs = k.find_all("svg")
                for svg in svgs:
                    self.chart_tables(svg)
                # a diagram carries its own text: the markdown twin has to carry
                # it too, or the picture's content is lost to an agent reading
                # the .md
                for svg in svgs:
                    texts = [norm(inline(t)) for t in svg.find_all("text")]
                    texts = [t for t in texts if t]
                    if texts and not svg.find_all("table"):
                        self.emit("> " + " / ".join(texts))
                        self.emit()
                for p in k.find_all("p"):
                    t = norm(inline(p))
                    if t:
                        self.emit("*" + t + "*")
                        self.emit()
                continue
            if tag == "svg":
                self.chart_tables(k)
                continue
            if tag in ("table",) or (tag == "div" and "tablewrap" in cls):
                self.table(k if tag == "table" else k.find_all("table")[0]
                           if k.find_all("table") else k)
                self.emit()
                continue
            if tag == "div" and "eyebrow" in cls:
                label = norm(inline(k))
                if nxt is not None and nxt.tag == "h3":
                    continue                     # folded into the heading below
                if label:
                    self.emit("**" + label + "**")
                    self.emit()
                continue
            if tag == "h1":
                self.emit("# " + norm(inline(k)))
                self.emit()
                continue
            if tag in ("h2", "h3"):
                label = ""
                if i and kids[i - 1].tag == "div" and "eyebrow" in kids[i - 1].cls():
                    label = norm(inline(kids[i - 1]))
                lvl = "##" if tag == "h2" else "###"
                title = norm(inline(k))
                head = lvl + " " + (label + " - " if label else "") + title
                self.emit(head)
                self.emit()
                continue
            if tag == "p":
                t = norm(inline(k))
                if t:
                    self.emit(t)
                    self.emit()
                continue
            if tag in ("ul", "ol"):
                for li in k.find_all("li"):
                    self.emit("- " + norm(inline(li)))
                self.emit()
                continue
            if tag == "div" and "facts" in cls:
                for d in k.kids:
                    if d.tag is None:
                        continue
                    t = norm(fact_line(d))
                    if t:
                        self.emit("- " + t)
                self.emit()
                continue
            if tag == "footer":
                for d in k.kids:
                    if d.tag is None:
                        continue
                    t = norm(inline(d)) if d.tag else norm(d.text or "")
                    if t:
                        self.emit("*" + t + "*")
                        self.emit()
                continue
            if tag in ("header", "main", "body", "html", "section", "div", "span", "b", "strong"):
                self.walk(k)
                continue
            # anything else: descend
            self.walk(k)


def main():
    capture_charts()
    src = open(os.path.join(HERE, "ORDER_OF_EVENTS.html")).read()
    root = parse(src)
    md = Md()
    md.walk(root)
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(md.lines))
    body = body.replace(" \n", "\n").strip() + "\n"
    body += ("\n---\n\n*Agent-readable twin of `ORDER_OF_EVENTS.html`. Both come from "
             "`order_of_events.py` and cannot drift: this file is written by "
             "`order_of_events_md.py`, which takes the chart numbers from the "
             "generator's own chart arguments, not from the SVG. Regenerate with "
             "`python3 engine/linux/order_of_events.py && "
             "python3 engine/linux/order_of_events_md.py`.*\n")
    out = os.path.join(HERE, "ORDER_OF_EVENTS.md")
    with open(out, "w") as f:
        f.write(body)
    print("wrote ORDER_OF_EVENTS.md", len(body), "bytes,", len(CHARTS), "charts")


if __name__ == "__main__":
    main()
