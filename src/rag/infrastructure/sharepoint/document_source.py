from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from pydantic import BaseModel, ConfigDict

from rag.domain.knowledge import RawDataObject
from rag.infrastructure.sharepoint.client import SharePointClient

logger = logging.getLogger(__name__)


class DocumentSource(ABC, BaseModel):
    """
    Base class for custom document loaders (Local, SharePoint, GDrive) in Infrastructure.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def get_files(self) -> list[Path]:
        pass

    @abstractmethod
    def get_raw_data_objects(self) -> list[RawDataObject]:
        pass


class SPDocumentSource(DocumentSource):
    """SharePoint Document Source that uses SharePointClient to fetch RawDataObjects."""

    client: SharePointClient
    download_dir: Path | None = None
    library_name: str | None = None

    async def fetch_raw_data_async(self) -> list[RawDataObject]:
        """Connect to SharePoint and fetch all supported files as RawDataObjects (with raw bytes)."""
        self.client.connect()
        try:
            # 1) Get all document libraries from SharePoint site
            lists = await self.client.get_file_list(
                self.client.site_url,
                document_libraries_only=True,
            )

            if self.library_name:
                lists = [
                    l for l in lists
                    if self.library_name.lower() in (l.name.lower(), l.display_name.lower())
                ]

            if not lists:
                return []

            # 2) Get site_id from the first list's parent_site_id
            site_id = lists[0].parent_site_id

            # 3) Map lists to Drives
            drive_pairs = await self.client.get_list_drive_pairs(site_id, lists)

            # 4) Download raw bytes for every file and wrap in RawDataObject
            raw_objects: list[RawDataObject] = []
            for pair in drive_pairs:
                sp_files = await self.client.list_all_drive_items(drive_id=pair.drive_id)

                for sp_file in sp_files:
                    if not sp_file.is_supported_document:
                        logger.info("Skipping unsupported SharePoint file: %s", sp_file.name)
                        continue

                    raw_bytes = await self.client.download_file(
                        pair.drive_id, sp_file.id, sp_file.name
                    )
                    if not raw_bytes:
                        logger.warning("Skipping '%s' because download failed or file is empty.", sp_file.name)
                        continue

                    raw_obj = RawDataObject(
                        source_id=sp_file.id,
                        source_type="sharepoint",
                        file_name=sp_file.name,
                        extension=sp_file.extension,
                        mime_type=sp_file.mime_type,
                        web_url=sp_file.web_url,
                        site_id=site_id,
                        drive_id=pair.drive_id,
                        size_bytes=sp_file.size or len(raw_bytes),
                        raw_bytes=raw_bytes,
                        metadata={
                            "list_id": pair.list_id,
                            "list_name": pair.list.display_name,
                            "relative_path": sp_file.relative_path,
                            "created_date_time": sp_file.created_date_time,
                            "last_modified_date_time": sp_file.last_modified_date_time,
                        },
                    )
                    raw_objects.append(raw_obj)

            logger.info("Fetched %d RawDataObject(s) from SharePoint.", len(raw_objects))
            return raw_objects
        finally:
            await self.client.disconnect()

    async def _fetch_files_async(self) -> list[Path]:
        raw_objects = await self.fetch_raw_data_async()
        target_dir = self.download_dir or Path("Data/sharepoint_downloads")
        target_dir.mkdir(parents=True, exist_ok=True)

        downloaded_files: list[Path] = []
        for raw_obj in raw_objects:
            file_path = target_dir / raw_obj.file_name
            file_path.write_bytes(raw_obj.raw_bytes)
            downloaded_files.append(file_path)
        return downloaded_files

    def get_files(self) -> list[Path]:
        """Download files locally and return their Paths."""
        return asyncio.run(self._fetch_files_async())

    def get_raw_data_objects(self) -> list[RawDataObject]:
        """Fetch SharePoint files directly as RawDataObjects (in-memory raw bytes + metadata)."""
        return asyncio.run(self.fetch_raw_data_async())


class LocalDocumentSource(DocumentSource):
    folder_path: Path

    def get_files(self) -> list[Path]:
        """Read files from local folder/path."""
        return [file for file in self.folder_path.iterdir() if file.is_file()]

    def get_raw_data_objects(self) -> list[RawDataObject]:
        """Load local files into RawDataObjects."""
        raw_objects: list[RawDataObject] = []
        for file in self.get_files():
            raw_bytes = file.read_bytes()
            ext = file.suffix.lstrip(".").lower()
            raw_objects.append(
                RawDataObject(
                    source_id=str(file.resolve()),
                    source_type="local",
                    file_name=file.name,
                    extension=ext,
                    size_bytes=len(raw_bytes),
                    raw_bytes=raw_bytes,
                )
            )
        return raw_objects


class GDriveDocumentSource(DocumentSource):
    def get_files(self) -> list[Path]:
        raise NotImplementedError

    def get_raw_data_objects(self) -> list[RawDataObject]:
        raise NotImplementedError
