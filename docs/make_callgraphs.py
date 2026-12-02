"""Call graphs of lib/MyLib.py (like the call graphs of Doxygen), as clickable SVG images.

Run it from the docs/ folder, before building the documentation:

    python3 make_callgraphs.py                    graphs of the entry points + docs/callgraphs.rst
    python3 make_callgraphs.py run_whole          graph of one function (callees, depth 2)
    python3 make_callgraphs.py fit_theta --callers --depth 1     who calls fit_theta and what it calls

Options:  --depth N   how many levels of calls to follow (default 2)
          --callers   draw also the functions that call the chosen one

Needs Graphviz (the `dot` command):  brew install graphviz   or   sudo port install graphviz
A "call" is any use of the name of another function of MyLib.py inside a function (also when the function is
passed as an argument or called as lib.name). The analysis is static: it does not run the code.
Nodes are coloured by the section of MyLib.py and are links to the reference page (target "_top").
"""
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "lib" / "MyLib.py"
OUT = HERE / "_static" / "callgraphs"
ENTRY_POINTS = ["run_whole", "run_whole_simulations", "run_whole_bar_of_charge", "run_CT",
                "run_whole_all_energies", "run_whole_scatterers_only"]
PALETTE = ["#dbe9f6", "#dff0d8", "#fcefd0", "#f6dbe9", "#e5dbf6", "#d8f0ef", "#f6f0c8", "#f2d9d0",
           "#e2e2e2", "#cfe5c0", "#f9d6e3", "#d0dcf2", "#f3e1b8", "#d4efe0", "#e8d4f0", "#f0e0d0",
           "#d6e9f0", "#eef0c8", "#f0d0d0", "#d0f0d8", "#e0e0f8"]

text = LIB.read_text(encoding="utf-8")
tree = ast.parse(text)
funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

banner = re.compile(r"^#{10,}\n# (\d+)\.\s*(.+?)\s*\n#{10,}$", re.M)
starts = [(text[:m.start()].count("\n") + 1, int(m.group(1)), m.group(2)) for m in banner.finditer(text)]


def section_of(node):
    current = [s for s in starts if s[0] <= node.lineno]
    return (current[-1][1], current[-1][2]) if current else (0, "Before the first section")


section = {name: section_of(node) for name, node in funcs.items()}


def uses(node):
    found = set()
    for x in ast.walk(node):
        if isinstance(x, ast.Name) and x.id in funcs and x.id != node.name:
            found.add(x.id)
        elif (isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)
              and x.value.id in ("lib", "library_module") and x.attr in funcs and x.attr != node.name):
            found.add(x.attr)
    return found


callees = {name: uses(node) for name, node in funcs.items()}
callers = {name: set() for name in funcs}
for a, targets in callees.items():
    for b in targets:
        callers[b].add(a)


def bfs(root, graph, depth):
    seen = {root: 0}
    queue = [root]
    while queue:
        a = queue.pop(0)
        if seen[a] >= depth:
            continue
        for b in sorted(graph[a]):
            if b not in seen:
                seen[b] = seen[a] + 1
                queue.append(b)
    return seen


def make_dot(root, depth, with_callers):
    down = bfs(root, callees, depth)
    up = bfs(root, callers, depth) if with_callers else {root: 0}
    nodes = set(down) | set(up)
    colors = {}
    for sec in sorted({section[n] for n in nodes}):
        colors[sec] = PALETTE[sec[0] % len(PALETTE)]
    out = ['digraph G {', '  rankdir=LR; nodesep=0.15; ranksep=0.7; fontname="Helvetica";',
           '  node [shape=box, style="filled,rounded", fontname="Helvetica", fontsize=10, height=0.3];',
           '  edge [color="#555555", arrowsize=0.7, dir=back];']
    for n in sorted(nodes):
        truncated = (n in down and down[n] == depth and callees[n]) or (n in up and up[n] == depth and callers[n])
        attrs = [f'label="{n}"', f'fillcolor="{colors[section[n]]}"',
                 f'URL="../../reference.html#lib.MyLib.{n}"', 'target="_top"',
                 f'tooltip="{section[n][0]}. {section[n][1]}"']
        if n == root:
            attrs.append('penwidth=3')
        elif truncated:
            attrs.append('style="filled,rounded,dashed"')
        out.append(f'  "{n}" [{", ".join(attrs)}];')
    for a in sorted(nodes):
        for b in sorted(callees[a] & nodes):
            out.append(f'  "{a}" -> "{b}";')
    rows = "".join(
        f'<TR><TD BGCOLOR="{colors[sec]}" ALIGN="LEFT"><FONT POINT-SIZE="9">{sec[0]}. {sec[1]}</FONT></TD></TR>'
        for sec in sorted(colors))
    out.append('  legend [shape=plaintext, label=<<TABLE BORDER="1" CELLBORDER="1" CELLSPACING="0" CELLPADDING="3">'
               '<TR><TD><B>Sections of MyLib.py</B></TD></TR>' + rows + '</TABLE>>];')
    out.append('}')
    return "\n".join(out), len(nodes)


def render(root, depth, with_callers):
    dot_text, count = make_dot(root, depth, with_callers)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{root}_d{depth}{'_callers' if with_callers else ''}"
    (OUT / f"{stem}.dot").write_text(dot_text, encoding="utf-8")
    if shutil.which("dot") is None:
        print("Graphviz not found: the .dot file was written, install it with 'brew install graphviz' "
              "or 'sudo port install graphviz' and run the script again.")
        return None, count
    subprocess.run(["dot", "-Tsvg", str(OUT / f"{stem}.dot"), "-o", str(OUT / f"{stem}.svg")], check=True)
    return stem, count


def svg_size(path):
    head = path.read_text(encoding="utf-8")[:2000]
    m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', head)
    return (float(m.group(1)), float(m.group(2))) if m else (1000.0, 600.0)


args = sys.argv[1:]
depth = 2
with_callers = False
names = []
i = 0
while i < len(args):
    if args[i] == "--depth":
        depth = int(args[i + 1])
        i += 2
    elif args[i] == "--callers":
        with_callers = True
        i += 1
    else:
        names.append(args[i])
        i += 1

if names:
    for name in names:
        if name not in funcs:
            sys.exit(f"{name!r} is not a function of MyLib.py")
        stem, count = render(name, depth, with_callers)
        print(f"{name}: {count} functions -> {OUT / (str(stem) + '.svg')}")
    sys.exit(0)

rst = ["Call graphs", "===========", "",
       "Each graph starts from one **entry point** (thick border) and shows the functions it calls, down to "
       f"{depth} levels. An arrow ``a -> b`` means that ``a`` is used by ``b`` (``a`` serves ``b``). Dashed boxes have further calls that are "
       "not drawn. The colour is the section of ``MyLib.py`` (see the legend). Click on a box to open the "
       "documentation of that function. To draw any other function use "
       "``python3 make_callgraphs.py <function> [--depth N] [--callers]``.", ""]
for name in ENTRY_POINTS:
    if name not in funcs:
        continue
    stem, count = render(name, depth, False)
    if stem is None:
        continue
    w, h = svg_size(OUT / f"{stem}.svg")
    title = f"``{name}`` ({count} functions)"
    rst += [title, "-" * len(title), "",
            ".. raw:: html", "",
            f'   <object data="_static/callgraphs/{stem}.svg" type="image/svg+xml" '
            f'style="width:100%; aspect-ratio:{w:.0f} / {h:.0f};"></object>',
            f'   <p><a href="_static/callgraphs/{stem}.svg" target="_blank">Open the graph in a new tab</a></p>', ""]
    print(f"{name}: {count} functions")
(HERE / "callgraphs.rst").write_text("\n".join(rst) + "\n", encoding="utf-8")
print("written callgraphs.rst")
