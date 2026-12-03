"""Generate a C++ constant table from the original integer certificates."""
import json
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
doc = json.loads(source.read_text())
assert (doc["mixture_total"], doc["row_total"], doc["weight_total"]) == (10**9, 10**13, 10**10)
lines = []
specs = []
for n, strategy in doc["strategies"].items():
    for index, component in enumerate(strategy["components"]):
        name = f"rows_{n}_{index}"
        lines.append(f"static constexpr RawRow {name}[] = {{")
        for mass, cells, weights in component["rows"]:
            assert cells == sorted(set(cells)) and len(cells) == int(n)
            assert len(weights) == int(n) and sum(weights) == doc["weight_total"]
            pack = lambda seq: "{" + ",".join(map(str, seq)) + "}"
            lines.append(f"  {{{mass}ULL,{pack(cells)},{pack(weights)}}},")
        lines.append("};")
        specs.append(f"  {{{n},{component['cell_count']},{component['mixture_mass']}U,"
                     f"{name},sizeof({name})/sizeof(*{name})}},")
lines += ["static constexpr RawComponent specs[] = {", *specs, "};",
          "static constexpr double bounds[] = {0,1," +
          ",".join(doc["strategies"][str(n)]["variance_bound"] for n in range(2,9)) + "};"]
dest.write_text("\n".join(lines) + "\n")
