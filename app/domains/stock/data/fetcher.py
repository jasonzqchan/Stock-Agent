import os
from urllib.parse import urlparse

import requests

from app.core.config import get_config
from app.domains.stock.data.ingest import DocumentIngestor, save_source_file


class ScheduledIngestFetcher:
    def __init__(self) -> None:
        self.ingestor = DocumentIngestor()
        self._config = get_config()

    def _filename_from_url(self, url: str) -> str:
        parsed = urlparse(url)
        name = os.path.basename(parsed.path)
        if not name:
            name = "source_document"
        return name

    def fetch_and_ingest_sources(self) -> int:
        if not self._config.scheduled_ingest_urls:
            return 0

        total_chunks = 0
        os.makedirs(self._config.ingest_sources_dir, exist_ok=True)
        for url in self._config.scheduled_ingest_urls:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            file_name = self._filename_from_url(url)
            saved_path = save_source_file(file_name, response.content)
            total_chunks += self.ingestor.ingest_path(saved_path)

        return total_chunks


def fetch_and_ingest_sources() -> int:
    fetcher = ScheduledIngestFetcher()
    return fetcher.fetch_and_ingest_sources()
