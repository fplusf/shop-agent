"""Shop data the tools work on: products parsed from Instagram posts, synthetic stock, order drafts.

All data is synthetic (the Nilufar Store fixture from rag-eval-service). No real customers.
"""

import hashlib
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel
from rag_eval.kb import Shop, load_shop
from rag_eval.retrieve import KeywordIndex

DATA = Path(__file__).resolve().parents[2] / "data" / "shop.json"

PRICE = re.compile(r"(?:Цена|Нарх)\s*:\s*(\d+)")
SIZES = re.compile(r"(?:Размеры|Размер|Андозаҳо|Андоза)\s*:\s*([^.]+)\.")
# Product names in captions are the Latin words: "Milano", "Oversize Black", "Silk Touch".
NAME = re.compile(r"[A-Z][A-Za-z]+(?:[ -][A-Z][A-Za-z]+)*")


class Product(BaseModel):
    id: str
    name: str
    price: int
    sizes: list[str]
    caption: str


def _sizes(caption: str) -> list[str]:
    m = SIZES.search(caption)
    if not m:
        return ["one size"]
    return [s.strip() for s in m.group(1).split(",") if s.strip()]


def parse_products(shop: Shop) -> list[Product]:
    out = []
    for p in shop.posts:
        price, name = PRICE.search(p["caption"]), NAME.search(p["caption"])
        if price and name:  # the sale post has neither a single price nor a product name
            out.append(Product(id=p["id"], name=name.group(0), price=int(price.group(1)),
                               sizes=_sizes(p["caption"]), caption=p["caption"]))
    return out


@lru_cache
def shop() -> Shop:
    return load_shop(DATA)


@lru_cache
def index() -> KeywordIndex:
    return KeywordIndex(shop().chunks())


@lru_cache
def products() -> dict[str, Product]:
    return {p.id: p for p in parse_products(shop())}


def find_product(query: str) -> Product | None:
    """By id, by name (case-insensitive), or by the top keyword hit among posts."""
    q = query.strip().lower()
    for p in products().values():
        if q in (p.id, p.name.lower()) or p.name.lower() in q:
            return p
    for chunk in index().retrieve(query):
        if chunk.key.startswith("post:") and chunk.key[5:] in products():
            return products()[chunk.key[5:]]
    return None


def stock(product: Product, size: str) -> int:
    """Synthetic but stable stock: 0-3 units per size, so some sizes are sold out."""
    h = hashlib.sha256(f"{product.id}:{size.upper()}".encode()).digest()
    return h[0] % 4


class Orders:
    """Order drafts in SQLite. A draft is only confirmed after a human approves it (see graph.approve)."""

    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""create table if not exists orders (
            id integer primary key, product_id text, size text, qty integer,
            total integer, city text, status text default 'draft')""")

    def draft(self, product: Product, size: str, qty: int, city: str) -> dict:
        total = product.price * qty
        cur = self.db.execute("insert into orders(product_id,size,qty,total,city) values (?,?,?,?,?)",
                              (product.id, size, qty, total, city))
        self.db.commit()
        return {"order_id": cur.lastrowid, "product": product.name, "size": size, "qty": qty,
                "total_somoni": total, "city": city, "status": "draft"}

    def set_status(self, order_id: int, status: str) -> None:
        self.db.execute("update orders set status=? where id=?", (status, order_id))
        self.db.commit()

    def get(self, order_id: int) -> dict | None:
        row = self.db.execute("select id,product_id,size,qty,total,city,status from orders where id=?",
                              (order_id,)).fetchone()
        keys = ["order_id", "product_id", "size", "qty", "total_somoni", "city", "status"]
        return dict(zip(keys, row)) if row else None
