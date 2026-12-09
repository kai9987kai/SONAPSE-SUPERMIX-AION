from aion.observatory_builder import _build_main_observatory_html


def test_observatory_preserves_deep_link_boot_code():
    html = _build_main_observatory_html("{}")
    assert "if (location.hash) {" in html
    assert "selectTab(targetTab, false);" in html
    assert "renderEvidenceTables(LIVE_RECEIPTS);" in html
    assert "if (location.hash) {{" not in html
