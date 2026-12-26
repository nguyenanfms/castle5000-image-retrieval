import json

from PIL import Image
import pytest

from tools import start_local


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A fresh clone: indexes in runtime-data, and only the Git LFS pointer of the media archive."""
    ids = [f"08_{number}.jpg" for number in range(5000)]
    runtime, data = tmp_path / "runtime", tmp_path / "runtime-data"
    runtime.mkdir()
    (data / "regions-siglip2").mkdir(parents=True)
    (runtime / start_local.MEDIA).write_text("version https://git-lfs.github.com/spec/v1")
    for name in start_local.INDEX_FILES:
        (data / name).write_bytes(bytes(1024))
    (data / "ids.json").write_text(json.dumps(ids))
    (data / "regions-siglip2/manifest.json").write_text(json.dumps({"num_images": 5000, "complete": True}))
    monkeypatch.setattr(start_local, "RUNTIME", runtime)
    monkeypatch.setattr(start_local, "DATA", data)
    return data, ids


def test_own_images_replace_the_media_archive(clone, monkeypatch):
    data, ids = clone
    for folder in ("images", "thumbs"):
        (data / folder).mkdir()
        for image in ids[1:]:
            (data / folder / image).touch()
    with pytest.raises(ValueError, match="Missing media for 08_0.jpg"):
        start_local.prepare_data()

    Image.new("RGB", (640, 480)).save(data / "images" / ids[0])
    monkeypatch.syspath_prepend(start_local.ROOT / "tools")
    start_local.prepare_data()
    assert Image.open(data / "thumbs" / ids[0]).size == (320, 240)


def test_missing_images_are_downloaded(clone, monkeypatch):
    commands = []
    monkeypatch.setattr(start_local.subprocess, "run", lambda command, **_: commands.append(command))
    with pytest.raises(ValueError, match="Could not download the images"):
        start_local.prepare_data()
    assert commands == [["git", "lfs", "pull", "--include=runtime/castle5000-media.zip", "--exclude="]]


def test_index_pointer_asks_for_lfs(clone):
    data, _ = clone
    (data / "index.faiss").write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="index.faiss is missing or only a Git LFS pointer"):
        start_local.prepare_data()
