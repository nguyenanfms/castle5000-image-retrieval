import json
import zipfile

from PIL import Image
import pytest

from tools import start_local


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A clone holding the index archive but only the Git LFS pointer of the media archive."""
    ids = [f"08_{number}.jpg" for number in range(5000)]
    runtime, data = tmp_path / "runtime", tmp_path / "runtime-data"
    runtime.mkdir()
    (runtime / start_local.MEDIA).write_text("version https://git-lfs.github.com/spec/v1")
    with zipfile.ZipFile(runtime / start_local.SIGLIP, "w") as archive:
        for name in start_local.SIGLIP_FILES:
            archive.writestr(name, json.dumps(ids) if name == "ids.json" else
                             json.dumps({"num_images": 5000, "complete": True}))
    monkeypatch.setattr(start_local, "RUNTIME", runtime)
    monkeypatch.setattr(start_local, "DATA", data)
    return data, ids


def test_own_images_replace_the_media_archive(clone, monkeypatch):
    data, ids = clone
    for folder in ("images", "thumbs"):
        (data / folder).mkdir(parents=True)
        for image in ids[1:]:
            (data / folder / image).touch()
    with pytest.raises(ValueError, match="Missing media for 08_0.jpg"):
        start_local.prepare_data()

    Image.new("RGB", (640, 480)).save(data / "images" / ids[0])
    monkeypatch.syspath_prepend(start_local.ROOT / "tools")
    start_local.prepare_data()
    assert Image.open(data / "thumbs" / ids[0]).size == (320, 240)


def test_missing_media_without_own_images_asks_for_lfs(clone):
    with pytest.raises(ValueError, match="Missing Git LFS data for castle5000-media.zip"):
        start_local.prepare_data()
