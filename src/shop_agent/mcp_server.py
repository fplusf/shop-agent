"""The shop's tools, served over MCP (Model Context Protocol).

Any MCP client can use them: this repo's LangGraph agent, Claude Desktop, Cursor, a Bedrock or Vertex agent.
Run:  uv run shop-mcp            (stdio, what the agent spawns)
      uv run shop-mcp --http     (streamable HTTP on :8765/mcp)
"""

import os
import sys

from mcp.server.fastmcp import FastMCP

from shop_agent import catalog

mcp = FastMCP("nilufar-shop", host="127.0.0.1", port=8765)
orders = catalog.Orders(os.getenv("ORDERS_DB", ":memory:"))


@mcp.tool()
def search_knowledge(question: str) -> list[dict]:
    """Search the shop's knowledge base (delivery, payment, returns, hours, address, products).
    Works in Russian, Tajik and English. Returns the best chunks with their keys, to cite."""
    return [c.model_dump() for c in catalog.index().retrieve(question)]


@mcp.tool()
def find_product(query: str) -> dict:
    """Find one product by name or description, e.g. "пальто Milano" or "black hoodie".
    Returns id, name, price in somoni and sizes, or found=false."""
    p = catalog.find_product(query)
    if not p:
        return {"found": False}
    return {"found": True, **p.model_dump(exclude={"caption"})}


@mcp.tool()
def check_stock(product_id: str, size: str) -> dict:
    """How many units of a product are in stock in a given size."""
    p = catalog.products().get(product_id)
    if not p:
        return {"error": f"unknown product_id {product_id}"}
    if size not in p.sizes and p.sizes != ["one size"]:
        return {"error": f"size {size} does not exist, sizes are {p.sizes}"}
    return {"product_id": product_id, "size": size, "in_stock": catalog.stock(p, size)}


@mcp.tool()
def create_order_draft(product_id: str, size: str, qty: int, city: str) -> dict:
    """Create an order DRAFT. It is not confirmed: a shop employee approves it first.
    Call only after the customer said which product, size, quantity and delivery city."""
    p = catalog.products().get(product_id)
    if not p:
        return {"error": f"unknown product_id {product_id}"}
    if not 1 <= qty <= 10:
        return {"error": "qty must be 1 to 10; wholesale (10+) goes through the administrator"}
    left = catalog.stock(p, size)
    if left < qty:
        return {"error": f"only {left} left in size {size}"}
    return orders.draft(p, size, qty, city)


@mcp.tool()
def set_order_status(order_id: int, status: str) -> dict:
    """Staff only: confirm or reject a draft after human review. Not given to the model."""
    if status not in ("confirmed", "rejected"):
        return {"error": "status must be confirmed or rejected"}
    if not orders.get(order_id):
        return {"error": f"unknown order {order_id}"}
    orders.set_status(order_id, status)
    return orders.get(order_id)


def main() -> None:
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")


if __name__ == "__main__":
    main()
