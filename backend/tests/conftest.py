import os, pytest
from app.config import Settings
@pytest.fixture(autouse=True)
def _hermetic(monkeypatch, tmp_path):
    monkeypatch.setitem(Settings.model_config, 'env_file', None)
    for k in list(os.environ):
        if k.startswith(('QA_', 'SEARCH_', 'DRES_', 'EMBED_', 'REGION_', 'DETECTION_')):
            monkeypatch.delenv(k)
    # Searches made by tests are recorded in a throwaway file, never in output/search-history.sqlite3.
    monkeypatch.setenv('SEARCH_HISTORY_DB', str(tmp_path / 'search-history.sqlite3'))
