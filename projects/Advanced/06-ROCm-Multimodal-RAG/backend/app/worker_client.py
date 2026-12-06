"""HTTP client for the ROCm container."""
import httpx

from .config import settings


class WorkerClient:
    def __init__(self, base_url: str = settings.rocm_worker_url):
        # First calls download models; large PDF batches can take minutes.
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(1800, connect=10))

    def _post(self, url: str, payload: dict) -> dict:
        r = self._http.post(url, json=payload)
        r.raise_for_status()
        return r.json()

    def health(self) -> dict:
        r = self._http.get("/health", timeout=5)
        r.raise_for_status()
        return r.json()

    def inspect(self, path: str, source_type: str) -> dict:
        return self._post("/inspect", {"path": path, "source_type": source_type})

    def process(self, **kwargs) -> dict:
        return self._post("/process", kwargs)

    def embed_query(self, text: str) -> list[float]:
        return self._post("/embed/text", {"texts": [text], "is_query": True})["vectors"][0]

    def embed_clip_text(self, text: str) -> list[float]:
        return self._post("/embed/clip-text", {"texts": [text]})["vectors"][0]
