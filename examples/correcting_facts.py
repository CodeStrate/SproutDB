"""Let mentions vote on a value, correct it by hand, then hand it back to the vote."""

from sproutdb import PropPinnedError, SproutDB

db = SproutDB()
acme = db.merge_node("Acme Corp", "Org", {"founded": 2015, "address": {"city": "Oakland"}})


def founded():
    return db.get_node(acme.id).props["founded"]


db.merge_node("Acme Corp", "Org", {"founded": 2016})
print("1 vote each, the tie keeps the current value:", founded())

db.merge_node("Acme Corp", "Org", {"founded": 2016})
print("2016 now leads 2 to 1:", founded())

db.set_node_prop(acme.id, "founded", 2014)
db.merge_node("Acme Corp", "Org", {"founded": 2016})
print("corrected by hand and pinned:", founded())

db.unpin_node_prop(acme.id, "founded", revote=True)
print("unpinned, the majority decides again:", founded())

# Paths inside nested dicts can be corrected too.
db.set_node_prop(acme.id, ("address", "city"), "San Francisco")
try:
    db.set_node_prop(acme.id, "address", {"city": "Oakland"})
except PropPinnedError as e:
    print("PropPinnedError:", e)
