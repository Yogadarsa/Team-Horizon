"""Flowcharts (A, B, C) and the experimental architecture, in conventional flowchart notation.

One layout model per figure -> editable SVG (text as text) + editable .drawio + PNG preview.
Symbols: terminator (Start/End), process, decision, input/output (parallelogram), predefined process
(subroutine: double side bars), connector (small circle where flows join), data store (cylinder).
"""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Arial, Helvetica, sans-serif"
FS = 13           # font size (px)
LH = 16           # line height
STROKE = "#222222"
FILL = {"terminator": "#E8EEF7", "process": "#FFFFFF", "subroutine": "#FFFFFF", "decision": "#FFF6E0",
        "io": "#EEF5EA", "connector": "#222222", "store": "#F2F2F2", "group": "none"}


class Fig:
    def __init__(self, name, width, height):
        self.name, self.W, self.H = name, width, height
        self.nodes, self.edges, self.notes = {}, [], []

    def node(self, nid, shape, cx, cy, w, h, text="", bold=False):
        self.nodes[nid] = dict(id=nid, shape=shape, cx=cx, cy=cy, w=w, h=h, text=text, bold=bold)
        return self.nodes[nid]

    def port(self, nid, side):
        n = self.nodes[nid]
        cx, cy, w, h = n["cx"], n["cy"], n["w"], n["h"]
        if n["shape"] == "connector":
            r = n["w"] / 2
            return {"top": (cx, cy - r), "bottom": (cx, cy + r), "left": (cx - r, cy), "right": (cx + r, cy)}[side]
        k = 7 if n["shape"] == "io" else 0  # parallelogram: middle of the slanted side
        return {"top": (cx, cy - h / 2), "bottom": (cx, cy + h / 2), "left": (cx - w / 2 + k, cy),
                "right": (cx + w / 2 - k, cy)}[side]

    def edge(self, src, dst, via=(), label=None, label_at=None, dashed=False, arrow=True, anchor="start"):
        """src/dst = (node id, side). via = list of points between them."""
        pts = [self.port(*src)] + list(via) + [self.port(*dst)]
        if label and label_at is None:  # beside the first segment, close to where the edge leaves the node
            (x0, y0), (x1, y1) = pts[0], pts[1]
            if abs(x1 - x0) < 1:   # vertical
                label_at, anchor = (x0 + 7, y0 + 10 if y1 > y0 else y0 - 10), "start"
            else:                  # horizontal
                label_at = (x0 + (12 if x1 > x0 else -12), y0 - 11)
                anchor = "start" if x1 > x0 else "end"
        self.edges.append(dict(src=src, dst=dst, pts=pts, label=label, label_at=label_at, dashed=dashed,
                               arrow=arrow, anchor=anchor))

    def note(self, x, y, text, size=FS - 1, anchor="start", italic=False, bold=False):
        self.notes.append(dict(x=x, y=y, text=text, size=size, anchor=anchor, italic=italic, bold=bold))

    # ------------------------------------------------------------------ SVG
    def svg(self):
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{self.H}" '
             f'viewBox="0 0 {self.W} {self.H}" font-family="{FONT}" font-size="{FS}">',
             '<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" '
             f'markerUnits="userSpaceOnUse"><path d="M0,1 L9,5 L0,9 z" fill="{STROKE}"/></marker></defs>',
             f'<rect width="{self.W}" height="{self.H}" fill="#FFFFFF"/>']
        for n in self.nodes.values():
            if n["shape"] == "group":
                o.append(self._shape(n))
        for e in self.edges:
            d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(e["pts"]))
            o.append(f'<path d="{d}" fill="none" stroke="{STROKE}" stroke-width="1.3"'
                     + (' stroke-dasharray="5,4"' if e["dashed"] else "")
                     + (' marker-end="url(#arr)"' if e["arrow"] else "") + "/>")
        for n in self.nodes.values():
            if n["shape"] != "group":
                o.append(self._shape(n))
        for e in self.edges:
            if e["label"]:
                x, y = e["label_at"]
                o.append(self._text(x, y, e["label"], FS - 1, e["anchor"], halo=True))
        for t in self.notes:
            o.append(self._text(t["x"], t["y"], t["text"], t["size"], t["anchor"], italic=t["italic"], bold=t["bold"]))
        o.append("</svg>")
        return "\n".join(o)

    def _text(self, x, y, text, size, anchor, halo=False, italic=False, bold=False):
        lines = text.split("\n")
        y0 = y - (len(lines) - 1) * LH / 2
        style = (' font-style="italic"' if italic else "") + (' font-weight="bold"' if bold else "")
        halo_attr = ' stroke="#FFFFFF" stroke-width="4" paint-order="stroke"' if halo else ""
        spans = "".join(f'<tspan x="{x:.1f}" y="{y0 + i * LH:.1f}">{escape(l)}</tspan>' for i, l in enumerate(lines))
        return (f'<text text-anchor="{anchor}" dominant-baseline="central" font-size="{size}"{style}{halo_attr} '
                f'fill="#111111">{spans}</text>')

    def _shape(self, n):
        cx, cy, w, h, s = n["cx"], n["cy"], n["w"], n["h"], n["shape"]
        x, y = cx - w / 2, cy - h / 2
        st = f'fill="{FILL[s]}" stroke="{STROKE}" stroke-width="1.3"'
        if s == "terminator":
            g = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" {st}/>'
        elif s == "process":
            g = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {st}/>'
        elif s == "subroutine":
            g = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {st}/>'
                 f'<line x1="{x + 9}" y1="{y}" x2="{x + 9}" y2="{y + h}" stroke="{STROKE}" stroke-width="1.3"/>'
                 f'<line x1="{x + w - 9}" y1="{y}" x2="{x + w - 9}" y2="{y + h}" stroke="{STROKE}" stroke-width="1.3"/>')
        elif s == "decision":
            g = f'<polygon points="{cx},{y} {x + w},{cy} {cx},{y + h} {x},{cy}" {st}/>'
        elif s == "io":
            k = 14
            g = f'<polygon points="{x + k},{y} {x + w},{y} {x + w - k},{y + h} {x},{y + h}" {st}/>'
        elif s == "connector":
            g = f'<circle cx="{cx}" cy="{cy}" r="{w / 2}" fill="{STROKE}"/>'
        elif s == "store":
            e = 7
            g = (f'<path d="M{x},{y + e} A{w / 2},{e} 0 0,1 {x + w},{y + e} L{x + w},{y + h - e} '
                 f'A{w / 2},{e} 0 0,1 {x},{y + h - e} Z" {st}/>'
                 f'<path d="M{x},{y + e} A{w / 2},{e} 0 0,0 {x + w},{y + e}" fill="none" stroke="{STROKE}" stroke-width="1.3"/>')
        elif s == "group":
            g = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#FAFAFA" stroke="#888888" '
                 f'stroke-width="1.1" stroke-dasharray="6,4"/>')
        if n["text"] and s != "group":
            ty = cy + (e / 2 if s == "store" else 0)
            g += self._text(cx, ty, n["text"], FS, "middle", bold=n["bold"])
        return g

    # ------------------------------------------------------------------ draw.io
    def drawio(self):
        style = {
            "terminator": "rounded=1;arcSize=50;whiteSpace=wrap;html=1;fillColor=#E8EEF7;strokeColor=#222222;",
            "process": "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#222222;",
            "subroutine": "shape=process;whiteSpace=wrap;html=1;backgroundOutline=1;size=9;fixedSize=1;fillColor=#FFFFFF;strokeColor=#222222;",
            "decision": "rhombus;whiteSpace=wrap;html=1;fillColor=#FFF6E0;strokeColor=#222222;",
            "io": "shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;fixedSize=1;size=14;fillColor=#EEF5EA;strokeColor=#222222;",
            "connector": "ellipse;fillColor=#222222;strokeColor=#222222;",
            "store": "shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;size=7;fillColor=#F2F2F2;strokeColor=#222222;",
            "group": "rounded=1;arcSize=3;dashed=1;fillColor=#FAFAFA;strokeColor=#888888;verticalAlign=top;align=left;spacingLeft=6;",
        }
        common = f"fontFamily=Arial;fontSize={FS};"
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        order = [n for n in self.nodes.values() if n["shape"] == "group"] + \
                [n for n in self.nodes.values() if n["shape"] != "group"]
        for n in order:
            val = escape(n["text"]).replace("\n", "&lt;br&gt;") if n["shape"] != "group" else ""
            if n["bold"]:
                val = "&lt;b&gt;" + val + "&lt;/b&gt;"
            cells.append(f'<mxCell id="{n["id"]}" value="{val}" style="{style[n["shape"]]}{common}" vertex="1" parent="1">'
                         f'<mxGeometry x="{n["cx"] - n["w"] / 2}" y="{n["cy"] - n["h"] / 2}" width="{n["w"]}" '
                         f'height="{n["h"]}" as="geometry"/></mxCell>')
        rel = {"top": (0.5, 0), "bottom": (0.5, 1), "left": (0, 0.5), "right": (1, 0.5)}
        for i, e in enumerate(self.edges):
            (s, ss), (t, ts) = e["src"], e["dst"]
            def relp(nid, p):  # exact attachment point of the drawn line, relative to the node box
                n = self.nodes[nid]
                return (round((p[0] - (n["cx"] - n["w"] / 2)) / n["w"], 4), round((p[1] - (n["cy"] - n["h"] / 2)) / n["h"], 4))
            ex, ey = relp(s, e["pts"][0])
            nx, ny = relp(t, e["pts"][-1])
            st = (f"edgeStyle=none;rounded=0;html=1;exitX={ex};exitY={ey};exitDx=0;exitDy=0;entryX={nx};entryY={ny};"
                  f"entryDx=0;entryDy=0;strokeColor=#222222;strokeWidth=1.3;"
                  + ("endArrow=block;endFill=1;endSize=7;" if e["arrow"] else "endArrow=none;")
                  + ("dashed=1;" if e["dashed"] else "") + common)
            pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in e["pts"][1:-1])
            cells.append(f'<mxCell id="e{i}" style="{st}" edge="1" parent="1" source="{s}" target="{t}">'
                         f'<mxGeometry relative="1" as="geometry">'
                         + (f'<Array as="points">{pts}</Array>' if pts else "") + '</mxGeometry></mxCell>')
            if e["label"]:
                x, y = e["label_at"]
                w = max(len(l) for l in e["label"].split("\n")) * 7 + 8
                h = LH * len(e["label"].split("\n")) + 4
                x0 = x if e["anchor"] == "start" else x - w / 2 if e["anchor"] == "middle" else x - w
                al = {"start": "left", "middle": "center", "end": "right"}[e["anchor"]]
                cells.append(f'<mxCell id="l{i}" value="{escape(e["label"]).replace(chr(10), "&lt;br&gt;")}" '
                             f'style="text;html=1;align={al};verticalAlign=middle;labelBackgroundColor=#FFFFFF;{common}fontSize={FS - 1};" '
                             f'vertex="1" parent="1"><mxGeometry x="{x0}" y="{y - h / 2}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        for j, t in enumerate(self.notes):
            lines = t["text"].split("\n")
            w = max(len(l) for l in lines) * 7.2 + 8
            h = LH * len(lines) + 4
            x0 = t["x"] if t["anchor"] == "start" else t["x"] - w / 2 if t["anchor"] == "middle" else t["x"] - w
            al = {"start": "left", "middle": "center", "end": "right"}[t["anchor"]]
            fs = ("fontStyle=2;" if t["italic"] else "") + ("fontStyle=1;" if t["bold"] else "")
            cells.append(f'<mxCell id="n{j}" value="{escape(t["text"]).replace(chr(10), "&lt;br&gt;")}" '
                         f'style="text;html=1;align={al};verticalAlign=middle;{common}fontSize={t["size"]};{fs}" vertex="1" parent="1">'
                         f'<mxGeometry x="{x0}" y="{t["y"] - h / 2}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return (f'<mxfile host="app.diagrams.net"><diagram name="{self.name}" id="{self.name}">'
                f'<mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
                f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.W}" pageHeight="{self.H}" math="0" shadow="0">'
                f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>')


# ====================================================================== figures
def fig_a():
    f = Fig("Strategy A", 470, 640)
    M, R = 190, 385
    f.node("start", "terminator", M, 28, 110, 32, "Start")
    f.node("task", "io", M, 86, 250, 40, "Task: description\n+ visible test")
    f.node("prompt", "process", M, 150, 250, 40, "Build the prompt:\ndescription + visible test")
    f.node("llm", "subroutine", M, 214, 250, 40, "LLM call (one generation)")
    f.node("extract", "process", M, 278, 250, 40, "Extract the solution code\nfrom the answer")
    f.node("found", "decision", M, 358, 170, 70, "Code\nfound?")
    f.node("nocode", "process", R, 358, 130, 40, "Result:\nno code")
    f.node("eval", "subroutine", M, 446, 250, 40, "Run the code on the\nhidden tests (sandbox)")
    f.node("join", "connector", M, 500, 9, 9)
    f.node("rec", "io", M, 548, 250, 40, "Record: solved, status,\ntokens, time")
    f.node("end", "terminator", M, 608, 110, 32, "End")
    for a, b in [("start", "task"), ("task", "prompt"), ("prompt", "llm"), ("llm", "extract"), ("extract", "found")]:
        f.edge((a, "bottom"), (b, "top"))
    f.edge(("found", "bottom"), ("eval", "top"), label="yes")
    f.edge(("found", "right"), ("nocode", "left"), label="no")
    f.edge(("eval", "bottom"), ("join", "top"))
    f.edge(("nocode", "bottom"), ("join", "right"), via=[(R, 500)])
    f.edge(("join", "bottom"), ("rec", "top"))
    f.edge(("rec", "bottom"), ("end", "top"))
    return f


def fig_b():
    f = Fig("Strategy B", 560, 744)
    L, M, R = 16, 200, 462           # loop-return lane, main column, exit column
    f.node("start", "terminator", M, 22, 110, 28, "Start")
    f.node("task", "io", M, 70, 230, 38, "Task: description\n+ visible test")
    f.node("prompt", "process", M, 126, 230, 38, "Prompt = description\n+ visible test")
    f.node("loop", "connector", M, 166, 9, 9)
    f.node("llm", "subroutine", M, 202, 230, 38, "LLM call;\nextract the code")
    f.node("vis", "subroutine", M, 258, 230, 38, "Compile and run the\nvisible test (sandbox)")
    f.node("pass", "decision", M, 330, 180, 70, "Visible test\npassed?")
    f.node("same", "decision", M, 428, 220, 90, "Same code and\nsame error as the\nprevious attempt?")
    f.node("left", "decision", M, 528, 180, 70, "Repairs used\n< 5?")
    f.node("fix", "process", M, 622, 230, 68, "Repair prompt =\ndescription + visible\ntest + last code\n+ error message")
    f.node("join", "connector", R, 600, 9, 9)
    f.node("eval", "subroutine", R, 652, 170, 52, "Run the last code\non the hidden tests\n(sandbox)")
    f.node("rec", "io", R, 716, 178, 40, "Record: solved, calls,\ntokens, time")
    f.node("end", "terminator", M, 716, 100, 28, "End")
    for a, b in [("start", "task"), ("task", "prompt"), ("prompt", "loop"), ("loop", "llm"), ("llm", "vis"),
                 ("vis", "pass")]:
        f.edge((a, "bottom"), (b, "top"))
    f.edge(("pass", "bottom"), ("same", "top"), label="no")
    f.edge(("same", "bottom"), ("left", "top"), label="no")
    f.edge(("left", "bottom"), ("fix", "top"), label="yes")
    f.edge(("fix", "left"), ("loop", "left"), via=[(L, 622), (L, 166)])
    f.note(L + 8, 400, "next\nattempt\n(repair)", italic=True)
    f.edge(("pass", "right"), ("join", "top"), via=[(R, 330)], label="yes")
    f.edge(("same", "right"), ("join", "top"), via=[(R, 428)], label="yes", arrow=False)
    f.edge(("left", "right"), ("join", "top"), via=[(R, 528)], label="no", arrow=False)
    f.note(R + 8, 380, "end of\nthe loop", italic=True)
    f.edge(("join", "bottom"), ("eval", "top"))
    f.edge(("eval", "bottom"), ("rec", "top"))
    f.edge(("rec", "left"), ("end", "right"))
    return f


def fig_c():
    f = Fig("Strategy C", 616, 952)
    L0, L1, LC, M, R = 12, 30, 112, 340, 530
    f.node("start", "terminator", M, 22, 110, 28, "Start")
    f.node("task", "io", M, 74, 250, 36, "Task: description\n+ visible test")
    f.node("conv", "process", M, 128, 316, 40, "Conversation = agent instructions (5 tools,\nreply format, limits) + task")
    f.node("var", "decision", M, 196, 140, 56, "Variant?")
    f.node("a_llm", "subroutine", R, 196, 150, 52, "LLM call with\nA's prompt\n(one-shot)")
    f.node("a_save", "process", R, 262, 150, 52, "Save A's code as\nversion 1 (the\nagent's first step)")
    f.node("loop", "connector", M, 304, 9, 9)
    f.node("budget", "decision", M, 354, 170, 62, "Steps used\n< 24?")
    f.node("llm", "subroutine", M, 436, 250, 52, "LLM call: reply =\nTHOUGHT + ACTION (only\nthe first action is kept)")
    f.node("valid", "decision", M, 516, 170, 66, "Valid action\nand format?")
    f.node("fmt", "process", LC, 516, 150, 52, "Observation:\nreminder of the\nreply format")
    f.node("act", "decision", M, 606, 150, 66, "Action?")
    f.node("tool", "subroutine", LC, 606, 150, 84, "Run the tool:\nread code, check\nsyntax, or run\nthe visible test\n(sandbox)")
    f.node("full", "decision", M, 698, 170, 66, "6 versions\nalready saved?")
    f.node("save", "process", M, 772, 210, 40, "Save the code as a new\nversion; observation")
    f.node("rep", "decision", M, 850, 200, 72, "Same code saved\n3 times in a row?")
    f.node("obs", "process", LC, 850, 150, 52, "Add the\nobservation to the\nconversation")
    f.node("join", "connector", R, 850, 9, 9)
    f.node("eval", "subroutine", R, 922, 166, 44, "Hidden tests on the\nsaved code (sandbox)")
    f.node("rec", "io", M + 14, 922, 178, 40, "Record: solved, steps,\ntokens, time")
    f.node("end", "terminator", LC + 14, 922, 90, 28, "End")

    for a, b in [("start", "task"), ("task", "conv"), ("conv", "var")]:
        f.edge((a, "bottom"), (b, "top"))
    f.edge(("var", "bottom"), ("loop", "top"), label="C1")
    f.edge(("var", "right"), ("a_llm", "left"), label="C2")
    f.edge(("a_llm", "bottom"), ("a_save", "top"))
    f.edge(("a_save", "bottom"), ("loop", "right"), via=[(R, 304)])
    f.edge(("loop", "bottom"), ("budget", "top"))
    f.edge(("budget", "bottom"), ("llm", "top"), label="yes")
    f.edge(("llm", "bottom"), ("valid", "top"))
    f.edge(("valid", "left"), ("fmt", "right"), label="no")
    f.edge(("valid", "bottom"), ("act", "top"), label="yes")
    f.edge(("act", "left"), ("tool", "right"), label="other tool")
    f.edge(("act", "bottom"), ("full", "top"), label="write_code")
    f.edge(("full", "bottom"), ("save", "top"), label="no")
    f.edge(("save", "bottom"), ("rep", "top"))
    f.edge(("rep", "left"), ("obs", "right"), label="no")
    f.edge(("fmt", "left"), ("obs", "left"), via=[(L1, 516), (L1, 850)])
    f.edge(("tool", "left"), ("obs", "left"), via=[(L1, 606), (L1, 850)], arrow=False)
    f.edge(("obs", "bottom"), ("loop", "left"), via=[(LC, 892), (L0, 892), (L0, 304)])
    f.note(L0 + 6, 284, "next step", italic=True)
    f.edge(("budget", "right"), ("join", "top"), via=[(R, 354)], label="no (limit)")
    f.edge(("act", "right"), ("join", "top"), via=[(R, 606)], label="submit", arrow=False)
    f.edge(("full", "right"), ("join", "top"), via=[(R, 698)], label="yes (limit)", arrow=False)
    f.edge(("rep", "right"), ("join", "left"), label="yes")
    f.note(R + 8, 470, "end of\nthe loop", italic=True)
    f.edge(("join", "bottom"), ("eval", "top"))
    f.edge(("eval", "left"), ("rec", "right"))
    f.edge(("rec", "left"), ("end", "right"))
    return f


def fig_arch():
    f = Fig("Experimental architecture", 620, 640)
    C = 300
    f.node("data", "store", 92, 56, 150, 74, "MBPP+ v0.2.0\n(EvalPlus),\n378 tasks")
    f.node("load", "process", C, 56, 170, 84, "Task selection and\nloading: 90 main +\n6 dev tasks (pilot\ntasks excluded)")
    f.node("g_gen", "group", C, 262, 584, 220)
    f.note(34, 168, "Solution generation", bold=True)
    f.note(34, 186, "(no access to hidden tests)", size=FS - 1, italic=True)
    f.node("llm", "subroutine", 98, 278, 156, 84, "LLM: Qwen2.5-\nCoder-7B, DeepSeek-\nCoder-V2-Lite,\nSeed-Coder-8B")
    f.node("ctrl", "process", C, 278, 150, 84, "Strategy\ncontroller:\nA, B, C1, C2")
    f.node("sbx", "subroutine", 502, 278, 156, 84, "Sandbox:\ncompile and run\nthe visible test")
    f.node("eval", "subroutine", C, 432, 190, 66, "Independent\nevaluation: hidden\ntests (sandbox)")
    f.node("res", "store", C, 528, 190, 62, "Results: CSV,\nJSON, full logs")
    f.node("ana", "process", C, 610, 190, 44, "Analysis: statistics,\ncost, failures")
    f.edge(("data", "right"), ("load", "left"))
    f.edge(("load", "bottom"), ("ctrl", "top"))
    f.note(C + 8, 182, "prompt + visible test", size=FS - 1, italic=True)
    for (a, sa, b, sb, y, lab, ly) in [("ctrl", "left", "llm", "right", 262, "prompt", 248),
                                        ("llm", "right", "ctrl", "left", 294, "answer", 308),
                                        ("ctrl", "right", "sbx", "left", 262, "code", 248),
                                        ("sbx", "left", "ctrl", "right", 294, "error", 308)]:
        x0 = f.port(a, sa)[0]
        x1 = f.port(b, sb)[0]
        f.edges.append(dict(src=(a, sa), dst=(b, sb), pts=[(x0, y), (x1, y)], label=lab,
                            label_at=((x0 + x1) / 2, ly), dashed=False, arrow=True, anchor="middle"))
    f.edge(("ctrl", "bottom"), ("eval", "top"))
    f.note(C + 8, 386, "final code", size=FS - 1, italic=True)
    f.edge(("load", "right"), ("eval", "right"), via=[(604, 56), (604, 432)])
    f.note(596, 112, "hidden tests: only for\nthe final evaluation", size=FS - 1, italic=True, anchor="end")
    f.edge(("eval", "bottom"), ("res", "top"))
    f.edge(("res", "bottom"), ("ana", "top"))
    return f


FIGS = {"strategy_A_flowchart": fig_a, "strategy_B_flowchart": fig_b, "strategy_C_flowchart": fig_c,
        "experimental_architecture": fig_arch}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        f = fn()
        (out / f"{name}.svg").write_text(f.svg(), encoding="utf-8")
        (out / f"{name}.drawio").write_text(f.drawio(), encoding="utf-8")
    print("written", list(FIGS))
