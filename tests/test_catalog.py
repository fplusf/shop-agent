from shop_agent import catalog


def _milano() -> catalog.Product:
    return next(p for p in catalog.products().values() if p.name == "Milano")


def test_products_count():
    assert len(catalog.products()) == 39


def test_milano_price_and_sizes():
    milano = _milano()
    assert milano.price == 890
    assert milano.sizes == ["S", "M", "L"]


def test_find_product_hoodie():
    p = catalog.find_product("худи")
    assert p is not None
    assert p.name == "Oversize Black"


def test_stock_is_stable_and_bounded():
    milano = _milano()
    a = catalog.stock(milano, "M")
    b = catalog.stock(milano, "M")
    assert a == b
    assert 0 <= a <= 3


def test_orders_roundtrip():
    orders = catalog.Orders(":memory:")
    milano = _milano()
    draft = orders.draft(milano, "M", 2, "Dushanbe")
    assert draft["status"] == "draft"
    order_id = draft["order_id"]
    fetched = orders.get(order_id)
    assert fetched["status"] == "draft"
    orders.set_status(order_id, "confirmed")
    confirmed = orders.get(order_id)
    assert confirmed["status"] == "confirmed"
