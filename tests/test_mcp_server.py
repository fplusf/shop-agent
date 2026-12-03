from shop_agent import catalog, mcp_server


def _milano_id() -> str:
    return next(p.id for p in catalog.products().values() if p.name == "Milano")


def test_check_stock_unknown_size_errors():
    result = mcp_server.check_stock(_milano_id(), "ZZ")
    assert "error" in result


def test_create_order_draft_qty_zero_errors():
    result = mcp_server.create_order_draft(_milano_id(), "M", 0, "Dushanbe")
    assert "error" in result


def test_create_order_draft_qty_too_high_errors():
    result = mcp_server.create_order_draft(_milano_id(), "M", 11, "Dushanbe")
    assert "error" in result


def test_set_order_status_bad_status_errors():
    result = mcp_server.set_order_status(1, "shipped")
    assert "error" in result
