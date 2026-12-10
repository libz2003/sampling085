"""Generate a C++ constant table from the original integer certificates."""
import json
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
doc = json.loads(source.read_text())
assert (doc["mixture_total"], doc["row_total"], doc["weight_total"]) == (10**9, 10**13, 10**10)
for name in ("small_budget_upper.json", "phase_small_tables.json"):
    extra = json.loads((source.parent / name).read_text())
    for key in ("mixture_total", "row_total", "weight_total"):
        assert extra[key] == doc[key]
    doc["strategies"].update(extra["strategies"])
lines = []
specs = []
sizes = sorted(map(int, doc["strategies"]))
assert sizes == list(range(2, max(sizes) + 1))
for n in sizes:
    strategy = doc["strategies"][str(n)]
    for index, component in enumerate(strategy["components"]):
        name = f"rows_{n}_{index}"
        lines.append(f"static constexpr RawRow {name}[] = {{")
        for mass, cells, weights in component["rows"]:
            assert cells == sorted(set(cells)) and len(cells) == int(n)
            assert mass > 0 and min(weights) >= 0 and len(weights) == int(n) and sum(weights) == doc["weight_total"]
            pack = lambda seq: "{" + ",".join(map(str, seq)) + "}"
            lines.append(f"  {{{mass}ULL,{pack(cells)},{pack(weights)}}},")
        lines.append("};")
        specs.append(f"  {{{n},{component['cell_count']},{component['mixture_mass']}U,"
                     f"{name},sizeof({name})/sizeof(*{name})}},")
lines += ["static constexpr RawComponent specs[] = {", *specs, "};",
          "static constexpr int max_table_cells = " +
          str(max(c["cell_count"] for s in doc["strategies"].values() for c in s["components"])) + ";",
          "static constexpr double bounds[] = {0,1," +
          ",".join(doc["strategies"][str(n)]["variance_bound"] for n in sizes) + "};"]
dest.write_text("\n".join(lines) + "\n")
