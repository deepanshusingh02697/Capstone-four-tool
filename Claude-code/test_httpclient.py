from httpclient import fetch_json


def test_fetch_json_success(requests_mock):
    requests_mock.get(
        "https://example.com/data",
        json={"ok": True}
    )

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}