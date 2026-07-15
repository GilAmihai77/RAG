"""Raw PDFs and cropped figure images need somewhere to live outside the DB.

LocalObjectStore now, S3ObjectStore once STORAGE_BACKEND=s3 -- both implement
put/get so nothing else in the codebase needs to know which one is active.
"""
from abc import ABC, abstractmethod
from pathlib import Path

from rag.config import get_settings


class ObjectStore(ABC):
    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str) -> str:
        """Store `data` under `key`, return a URI that get() can resolve later."""
        ...

    @abstractmethod
    def get(self, uri: str) -> bytes: ...


class LocalObjectStore(ObjectStore):
    def __init__(self, root_dir: str | Path):
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str) -> str:
        path = self._root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"file://{path.resolve()}"

    def get(self, uri: str) -> bytes:
        path = Path(uri.removeprefix("file://"))
        return path.read_bytes()


class S3ObjectStore(ObjectStore):
    def __init__(self, bucket: str, region: str):
        import boto3

        self._bucket = bucket
        self._client = boto3.client("s3", region_name=region)

    def put(self, key: str, data: bytes, content_type: str) -> str:
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data, ContentType=content_type)
        return f"s3://{self._bucket}/{key}"

    def get(self, uri: str) -> bytes:
        _, _, rest = uri.partition("s3://")
        bucket, _, key = rest.partition("/")
        response = self._client.get_object(Bucket=bucket, Key=key)
        return response["Body"].read()


def get_object_store() -> ObjectStore:
    settings = get_settings()
    if settings.storage_backend == "local":
        return LocalObjectStore(settings.local_storage_dir)
    elif settings.storage_backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("S3_BUCKET must be set when STORAGE_BACKEND=s3")
        return S3ObjectStore(bucket=settings.s3_bucket, region=settings.aws_region)
    raise ValueError(f"Unknown storage backend: {settings.storage_backend}")
