"""Which spellings land on the same node, and what to do when one name fits several."""

from sproutdb import AmbiguousNodeNameError, SproutDB

db = SproutDB()
for spelling in ["Acme, Inc.", "ACME INC", "acme-inc", "“Acme Inc”", "Acme_Inc.", "Acme", "Acme Incorporated"]:
    node = db.merge_node(spelling, "Org")
    print(f"{spelling:20} -> {node.name}")

print("\nLabels keep the same name apart:")
db.merge_node("Mercury", "Planet")
db.merge_node("Mercury", "Element")
print([(n.name, n.label) for n in db.find_nodes("mercury")])

try:
    db.find_node("mercury")
except AmbiguousNodeNameError as e:
    print("AmbiguousNodeNameError, choose one of:", [n.label for n in e.matches])
