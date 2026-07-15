from rag.storage.object_store import LocalObjectStore


def test_local_object_store_roundtrip(tmp_path):
    store = LocalObjectStore(tmp_path)

    uri = store.put("figures/img1.png", b"fake-image-bytes", content_type="image/png")

    assert uri.startswith("file://")
    assert store.get(uri) == b"fake-image-bytes"


def test_local_object_store_creates_nested_dirs(tmp_path):
    store = LocalObjectStore(tmp_path / "objects")

    store.put("arxiv/1234/figures/a.png", b"data", content_type="image/png")

    assert (tmp_path / "objects" / "arxiv" / "1234" / "figures" / "a.png").exists()
