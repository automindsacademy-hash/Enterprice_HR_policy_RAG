import logging
import os

import httpx
import msal
import requests
from rag.env import load_environment
from rag.infrastructure.sharepoint.schemas import SharePointListSchema,SharePointListDrivePair,SharePointDriveItem,SharePointDriveQuota,SharePointDriveSchema,SharePointListInfo
from typing import Any


load_environment()

logger = logging.getLogger(__name__)

class SharePointClient:
    def __init__(
        self,
        tenant_id: str,
        client_id: str,
        client_secret: str,
        site_url: str,
        token_url: str = "https://login.microsoftonline.com/",
        graph_base_url: str = "https://graph.microsoft.com/v1.0",
        graph_scopes: str | list[str] = "https://graph.microsoft.com/.default",
        timeout_seconds : float = 30.0
    ):
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret
        self.site_url = site_url
        self.token_url = token_url.rstrip("/") + "/"
        self.graph_base_url = graph_base_url.rstrip("/")
        self.graph_scopes = (
            [graph_scopes] if isinstance(graph_scopes, str) else graph_scopes
        )
        self.access_token = None
        self._timeout_seconds = timeout_seconds
        self._client : httpx.AsyncClient | None = None


    def _require_client(self)->httpx.AsyncClient:
        """
        return the sharepoint HTTP client or raise error if not avaiable
        """
        if self._client is None:
            raise RuntimeError("Sahrepoint client is not connected")
        return self._client
    
    def get_access_token(self):
        try:
            app = msal.ConfidentialClientApplication(
                client_id=self.client_id,
                authority=f"{self.token_url}{self.tenant_id}",
                client_credential=self.client_secret,
            )

            token_json = app.acquire_token_for_client(scopes=self.graph_scopes)

            if not token_json or "access_token" not in token_json:
                error_description = (
                    token_json.get("error_description") if token_json else "Unknown error"
                )
                raise RuntimeError(f"Failed to get access token: {error_description}")

            self.access_token = token_json["access_token"]
            return self.access_token

        except Exception as exc:
            logger.exception("Error fetching Microsoft Graph access token")
            raise RuntimeError(f"Unable to get access token: {exc}") from exc
        
    def connect(self):
        self.access_token = self.get_access_token()
        self._client = httpx.AsyncClient(
            base_url=self.graph_base_url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.access_token}",
            },
        )
        logger.info("Connected to Microsoft Graph API")
        return self._client


    async def disconnect(self):
        """
        close the sharepoint client
        """

        logger.info("closing sharepoint HTTP client ")
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get_file_list(
            self,site_relative_Path: str,
            *,
            document_libraries_only:bool = True
    ) -> list[SharePointListSchema]:
        """
        list id for all the list from sp list.
        list can be documentylibraryor naything else

        
        """

        client = self._require_client()

        list_endpoint= f"sites/{site_relative_Path}:/lists"
        response  =  await client.get(list_endpoint)

        response.raise_for_status()

        lists= SharePointListSchema.from_graph_collection(response.json())
        if document_libraries_only:
            lists = [
                sp_list
                for sp_list in lists
                if sp_list.list_info.is_document_library and not sp_list.list_info.hidden
            ]
        logger.info(f"received total -{len(lists)} items from sharepoint")
        return lists

    async def get_list_drive(
                                self,
                                site_id: str,
                                list_id: str,
                            ) -> SharePointDriveSchema:
        """Resolve the drive backing a SharePoint list and parse into a dataclass.

        Args:
            site_id: Graph site id.
            list_id: Graph list id.

        Returns:
            Parsed ``SharePointDrive`` model.
        """
        client = self._require_client()
        endpoint = f"/sites/{site_id}/lists/{list_id}/drive"

        response = await client.get(endpoint)
        response.raise_for_status()

        drive = SharePointDriveSchema.from_dict(
            response.json(),
            list_id=list_id,
            site_id=site_id,
        )

        logger.debug(
            "Resolved drive %s for list %s",
            drive.id,
            list_id,
        )

        return drive

    async def list_drive_items(
                            self,
                            drive_id: str,
                            folder_path: str = "/",
                        ) -> list[SharePointDriveItem]:
        """List immediate children of a drive folder (non-recursive).

        """
        if not drive_id:
            raise ValueError("drive_id must not be empty")
        client = self._require_client()

        if folder_path in ("/", "", None):
            endpoint = f"/drives/{drive_id}/root/children"
            parent_path = ""
        else:
            normalized = folder_path.strip("/")
            endpoint = (
                f"/drives/{drive_id}/root:/{normalized}:/children"
            )
            parent_path = normalized

        response = await client.get(endpoint)
        response.raise_for_status()

        items = SharePointDriveItem.from_graph_collection(
            response.json(),
            drive_id=drive_id,
            parent_path=parent_path,
        )

        logger.debug(
            "Listed %s children for drive %s at %s",
            len(items),
            drive_id,
            folder_path,
        )

        return items

    async def _list_children_by_item_id(
        self,
        drive_id: str,
        item_id: str,
        *,
        parent_path: str,
    ) -> list[SharePointDriveItem]:
        """List immediate children of a folder by its drive item id."""

        client = self._require_client()
        endpoint = f"/drives/{drive_id}/items/{item_id}/children"

        response = await client.get(endpoint)
        response.raise_for_status()

        return SharePointDriveItem.from_graph_collection(
            response.json(),
            drive_id=drive_id,
            parent_path=parent_path,
        )

    async def get_list_drive_pairs(
                                    self,
                                    site_id: str,
                                    lists: list[SharePointListSchema],
                                                ) -> list[SharePointListDrivePair]:
        """For each list, resolve its drive and return correlated pairs for storage.

        Args:
            site_id: Graph site id.
            lists: Previously fetched list metadata models.

        Returns:
            List/drive pairs ready to persist or pass to ingestion.
        """
        pairs: list[SharePointListDrivePair] = []

        for sp_list in lists:
            try:
                drive = await self.get_list_drive(site_id, sp_list.id)
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "Skipping list '%s' (id=%s): unable to resolve drive (%s)",
                    sp_list.display_name,
                    sp_list.id,
                    exc,
                )
                continue

            if not drive.id:
                logger.warning(
                    "Skipping list '%s' (id=%s): resolved drive has empty drive_id",
                    sp_list.display_name,
                    sp_list.id,
                )
                continue

            pairs.append(
                SharePointListDrivePair(
                    list=sp_list,
                    drive=drive,
                )
            )

        return pairs


    async def list_all_drive_items(
        self,
        drive_id: str,
        *,
        files_only: bool = True,
    ) -> list[SharePointDriveItem]:
        """Recursively list all items under a drive root.

        Walks every folder via ``/items/{id}/children``. Use this when you need
        every nested file for ingestion.

        Args:
            drive_id: Graph drive id.
            files_only: When True, return only files (skip folder entries).
        """
        if not drive_id:
            logger.warning("Skipping list_all_drive_items: drive_id is empty")
            return []

        collected: list[SharePointDriveItem] = []

        # Stack of (folder_item_id | None for root, parent_path)
        stack: list[tuple[str | None, str]] = [(None, "")]

        while stack:
            folder_id, parent_path = stack.pop()

            if folder_id is None:
                children = await self.list_drive_items(
                    drive_id,
                    folder_path="/",
                )
            else:
                children = await self._list_children_by_item_id(
                    drive_id,
                    folder_id,
                    parent_path=parent_path,
                )

            for child in children:
                if child.is_folder:
                    stack.append((child.id, child.relative_path))

                    if not files_only:
                        collected.append(child)

                elif child.is_file:
                    collected.append(child)

        logger.info(
            "Recursive listing for drive %s returned %s items (files_only %s)",
            drive_id,
            len(collected),
            files_only,
        )

        return collected


    async def download_file(
        self,
        drive_id: str,
        item_id: str,
        file_name: str,
    ) -> bytes | None:
        """Download file content locally from a drive item. Returns None on failure."""

        try:
            client = self._require_client()
            endpoint = f"/drives/{drive_id}/items/{item_id}/content"

            response = await client.get(
                endpoint,
                follow_redirects=False,
            )

            if response.status_code not in (200, 302):
                response.raise_for_status()

            if response.status_code == 302:
                download_url = response.headers.get("Location")

                if not download_url:
                    raise RuntimeError("302 but no location header")

                async with httpx.AsyncClient(
                    follow_redirects=True,
                    timeout=self._timeout_seconds,
                ) as dl:
                    file_response = await dl.get(download_url)  # No auth header needed
                    file_response.raise_for_status()
                    return file_response.content

            logger.debug(
                "Downloading file %s from drive %s",
                file_name,
                drive_id,
            )

            return response.content

        except Exception as exc:
            logger.warning(
                "Skipping file '%s' (item_id=%s) due to download error: %s",
                file_name,
                item_id,
                exc,
            )
            return None


    async def get_item_metadata(
        self,
        drive_id: str,
        item_id: str,
    ) -> dict[str, Any]:
        """Fetch metadata for a drive item."""

        # TODO: GET /drives/{drive_id}/items/{item_id}
        logger.debug(
            "Fetching metadata for item %s in drive %s",
            item_id,
            drive_id,
        )

        raise NotImplementedError
