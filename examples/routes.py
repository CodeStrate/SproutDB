"""Walk a small rail network: breadth-first search, fewest stops and shortest distance."""

from sproutdb import InvalidWeightError, SproutDB

db = SproutDB()
city = {name: db.add_node(name, "City").id for name in ["Paris", "Lyon", "Dijon", "Geneva", "Milan"]}
name_of = {node_id: name for name, node_id in city.items()}

for src, dst, km in [
    ("Paris", "Lyon", 465),
    ("Paris", "Dijon", 315),
    ("Dijon", "Geneva", 200),
    ("Lyon", "Milan", 440),
    ("Geneva", "Milan", 250),
    ("Paris", "Geneva", 540),
]:
    db.add_edge(city[src], city[dst], "rail_to", {"km": km})


def show(path):
    return " -> ".join(name_of[node_id] for node_id in path)


print("Reachable from Paris, with the number of stops:")
for node_id, stops in db.bfs(city["Paris"]):
    print(f"  {stops} {name_of[node_id]}")

print("Within one stop:", [name_of[i] for i, _ in db.bfs(city["Paris"], max_depth=1)])
print("Fewest stops to Milan:", show(db.shortest_path(city["Paris"], city["Milan"])))
print("Shortest distance to Milan:", show(db.shortest_path(city["Paris"], city["Milan"], weight_key="km")))
print("Edges have a direction, Milan to Paris:", db.shortest_path(city["Milan"], city["Paris"]))

db.add_edge(city["Paris"], city["Milan"], "flies_to", {"km": "about 640"})
try:
    db.shortest_path(city["Paris"], city["Milan"], weight_key="km")
except InvalidWeightError as e:
    print("InvalidWeightError, weight was", repr(e.weight))
print(
    "Only rail_to edges:",
    show(db.shortest_path(city["Paris"], city["Milan"], weight_key="km", relation_type="rail_to")),
)
