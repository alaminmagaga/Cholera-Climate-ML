"""Build a reproducible Nigeria ADM1 adjacency list from geoBoundaries GeoJSON.

The source topology reuses boundary vertices. Two states are considered adjacent
when they share at least two rounded boundary vertices. Isolated units are
flagged in the metadata for manual review.
"""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/boundaries/geoBoundaries-NGA-ADM1/geoBoundaries-NGA-ADM1.geojson"
OUTPUT = ROOT / "data/processed_data/final/nigeria_adm1_adjacency.csv"
METADATA = ROOT / "data/processed_data/final/nigeria_adm1_adjacency_metadata.json"


def coordinate_points(geometry: dict, decimals: int = 5) -> set[tuple[float, float]]:
    points: set[tuple[float, float]] = set()

    def visit(value):
        if isinstance(value, list) and len(value) >= 2 and all(isinstance(x, (int, float)) for x in value[:2]):
            points.add((round(float(value[0]), decimals), round(float(value[1]), decimals)))
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(geometry.get("coordinates", []))
    return points


def main() -> None:
    source = json.loads(INPUT.read_text(encoding="utf-8"))
    states = {}
    for feature in source["features"]:
        name = feature["properties"]["shapeName"]
        states[name] = coordinate_points(feature["geometry"])

    edges = []
    for left, right in combinations(sorted(states), 2):
        shared = len(states[left].intersection(states[right]))
        if shared >= 2:
            edges.append({"state": left, "neighbor": right, "shared_vertices": shared})
            edges.append({"state": right, "neighbor": left, "shared_vertices": shared})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["state", "neighbor", "shared_vertices"])
        writer.writeheader(); writer.writerows(sorted(edges, key=lambda x: (x["state"], x["neighbor"])))

    counts = {name: sum(edge["state"] == name for edge in edges) for name in states}
    metadata = {
        "source": str(INPUT), "states": len(states), "directed_edges": len(edges),
        "undirected_edges": len(edges) // 2, "criterion": "at least two shared boundary vertices rounded to 5 decimals",
        "neighbor_counts": counts, "isolated_states": [name for name, count in counts.items() if count == 0],
    }
    METADATA.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
