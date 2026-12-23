"""``backend/tests/helpers/fakemongo`` plus the operators the owner-scoped routes use (aggregate, update_many, ``$or`` ...).

Only what the security tests need. Unknown operators raise, so a new query shape fails loudly instead of
silently matching everything (or nothing).
"""
from __future__ import annotations

import copy

from backend.tests.helpers import fakemongo as base


def match(doc: dict, flt: dict) -> bool:
    for key, cond in flt.items():
        if key == "$or":
            if not any(match(doc, f) for f in cond):
                return False
            continue
        value = base._get(doc, key)
        if isinstance(cond, dict) and any(str(k).startswith("$") for k in cond):
            for op, arg in cond.items():
                if op == "$type":
                    ok = arg == "string" and isinstance(value, str)
                elif op == "$in":
                    ok = value in arg
                elif op == "$lte":
                    ok = value is not None and value <= arg
                elif op == "$lt":
                    ok = value is not None and value < arg
                elif op == "$gt":
                    ok = value is not None and value > arg
                elif op == "$ne":
                    ok = value != arg
                elif op == "$exists":
                    ok = (value is not None) == arg
                elif op == "$regex":
                    import re
                    ok = isinstance(value, str) and re.search(arg, value, re.I) is not None
                elif op == "$options":
                    ok = True
                elif op == "$elemMatch":
                    ok = isinstance(value, list) and any(match(v, arg) for v in value)
                else:
                    raise NotImplementedError(op)
                if not ok:
                    return False
        elif value != cond:
            return False
    return True


class Coll(base.FakeColl):
    def __init__(self, owner_db: "Mongo"):
        super().__init__()
        self._db = owner_db

    def insert_one(self, doc):
        wanted = doc.get("_id")
        res = super().insert_one(doc)
        if wanted is not None:
            self.docs[-1]["_id"] = res.inserted_id = wanted
        return res

    def _hits(self, flt):
        return [d for d in self.docs if match(d, flt)]

    def find_one(self, flt, projection=None):
        return next((copy.deepcopy(d) for d in self._hits(flt)), None)

    def find(self, flt, projection=None):
        return base._Cursor(self._hits(flt))

    def count_documents(self, flt):
        return len(self._hits(flt))

    def update_many(self, flt, update):
        hits = self._hits(flt)
        for d in hits:
            for path, value in update.get("$set", {}).items():
                d[path] = copy.deepcopy(value)
        return base._Res(matched_count=len(hits), modified_count=len(hits))

    def update_one(self, flt, update, upsert=False):
        hits = self._hits(flt)[:1]
        for d in hits:
            for path, value in update.get("$set", {}).items():
                d[path] = copy.deepcopy(value)
        return base._Res(matched_count=len(hits), modified_count=len(hits), upserted_id=None)

    def find_one_and_update(self, flt, update, **_kw):
        hits = self._hits(flt)[:1]
        for d in hits:
            d.update(copy.deepcopy(update.get("$set", {})))
        return copy.deepcopy(hits[0]) if hits else None

    def delete_many(self, flt):
        gone = self._hits(flt)
        self.docs = [d for d in self.docs if d not in gone]
        return base._Res(deleted_count=len(gone))

    def delete_one(self, flt):
        for d in self._hits(flt)[:1]:
            self.docs.remove(d)
            return base._Res(deleted_count=1)
        return base._Res(deleted_count=0)

    def aggregate(self, pipeline, **_kw):
        rows = copy.deepcopy(self.docs)
        for stage in pipeline:
            (op, arg), = stage.items()
            if op == "$match":
                rows = [r for r in rows if match(r, arg)]
            elif op == "$sort":
                for k, direction in reversed(list(arg.items())):
                    rows.sort(key=lambda r: str(base._get(r, k) or ""), reverse=direction < 0)
            elif op == "$limit":
                rows = rows[:arg]
            elif op == "$addFields":
                for r in rows:
                    r.update(arg)
            elif op == "$project":
                drop = [k for k, v in arg.items() if v == 0]
                lit = {k: v.get("$literal") for k, v in arg.items() if isinstance(v, dict)}     # other expressions -> None
                keep = {k.split(".")[0] for k, v in arg.items() if v == 1 or isinstance(v, dict)}
                rows = [{**{k: v for k, v in r.items() if k not in drop and (not keep or k in keep or k == "_id")}, **lit} for r in rows]
            elif op == "$group":
                rows = [{"_id": None, "n": len(rows)}] if rows else []
            elif op == "$unionWith":
                rows += list(self._db[arg["coll"]].aggregate(arg["pipeline"]))
            else:
                raise NotImplementedError(op)
        return iter(rows)


class Mongo(base.FakeMongo):
    def __getitem__(self, name) -> Coll:
        return self.colls.setdefault(name, Coll(self))

    def snapshot(self) -> dict:
        return copy.deepcopy({n: c.docs for n, c in self.colls.items() if c.docs})
