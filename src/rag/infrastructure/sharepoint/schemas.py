
"""SharePoint / Microsoft Graph response schemas (dataclasses).

These models live in infrastructure because they mirror Graph JSON payloads,
not the canonical domain knowledge model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


@dataclass(slots=True)
class SharePointListInfo:
    """Nested ``list`` object on a Graph list resource."""

    template: str = ""
    hidden: bool = False
    content_types_enabled: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> SharePointListInfo:
        """Parse Graph ``list`` nested object."""
        data = payload or {}
        return cls(
            template=_as_str(data.get("template")),
            hidden=_as_bool(data.get("hidden")),
            content_types_enabled=_as_bool(data.get("contentTypesEnabled")),
        )

    @property
    def is_document_library(self) -> bool:
        """Return True when this list is a SharePoint document library."""
        return self.template.lower() in {"documentlibrary", "document_library"}


@dataclass(slots=True)
class SharePointListSchema:
    """SharePoint list / library metadata from Graph ``/sites/{id}/lists``."""

    id: str
    name: str
    display_name: str = ""
    description: str = ""
    web_url: str = ""
    created_date_time: str = ""
    last_modified_date_time: str = ""
    list_info: SharePointListInfo = field(default_factory=SharePointListInfo)
    parent_site_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SharePointListSchema:
        """Parse a single Graph list resource into a dataclass."""
        parent = payload.get("parentReference") or {}
        return cls(
            id=_as_str(payload.get("id")),
            name=_as_str(payload.get("name")),
            display_name=_as_str(payload.get("displayName") or payload.get("name")),
            description=_as_str(payload.get("description")),
            web_url=_as_str(payload.get("webUrl")),
            created_date_time=_as_str(payload.get("createdDateTime")),
            last_modified_date_time=_as_str(payload.get("lastModifiedDateTime")),
            list_info=SharePointListInfo.from_dict(payload.get("list")),
            parent_site_id=_as_str(parent.get("siteId")),
            raw=dict(payload),
        )

    @classmethod
    def from_graph_collection(cls, payload: dict[str, Any]) -> list[SharePointListSchema]:
        """Parse Graph collection JSON (``{"value": [...]}``) into list models."""
        items = payload.get("value", [])
        if not isinstance(items, list):
            return []
        return [cls.from_dict(item) for item in items if isinstance(item, dict)]


@dataclass(slots=True)
class SharePointDriveQuota:
    """Optional quota block on a Graph drive resource."""

    total: int | None = None
    used: int | None = None
    remaining: int | None = None
    deleted: int | None = None
    state: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> SharePointDriveQuota | None:
        """Parse Graph ``quota`` object when present."""
        if not payload:
            return None
        return cls(
            total=payload.get("total"),
            used=payload.get("used"),
            remaining=payload.get("remaining"),
            deleted=payload.get("deleted"),
            state=_as_str(payload.get("state")),
        )


@dataclass(slots=True)
class SharePointDriveSchema:
    """SharePoint drive metadata from Graph ``/lists/{id}/drive`` or ``/drives``."""

    id: str
    name: str
    drive_type: str = ""
    description: str = ""
    web_url: str = ""
    created_date_time: str = ""
    last_modified_date_time: str = ""
    list_id: str = ""
    site_id: str = ""
    quota: SharePointDriveQuota | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        list_id: str = "",
        site_id: str = "",
    ) -> SharePointDriveSchema:
        """Parse a Graph drive resource into a dataclass.

        Args:
            payload: Raw drive JSON from Graph.
            list_id: Optional parent list id when resolved via ``/lists/{id}/drive``.
            site_id: Optional parent site id for correlation.
        """
        parent = payload.get("parentReference") or {}
        sharepoint_ids = parent.get("sharepointIds") or {}
        return cls(
            id=_as_str(payload.get("id")),
            name=_as_str(payload.get("name")),
            drive_type=_as_str(payload.get("driveType")),
            description=_as_str(payload.get("description")),
            web_url=_as_str(payload.get("webUrl")),
            created_date_time=_as_str(payload.get("createdDateTime")),
            last_modified_date_time=_as_str(payload.get("lastModifiedDateTime")),
            list_id=list_id or _as_str(sharepoint_ids.get("listId")),
            site_id=site_id or _as_str(parent.get("siteId")),
            quota=SharePointDriveQuota.from_dict(payload.get("quota")),
            raw=dict(payload),
        )

    @classmethod
    def from_graph_collection(
        cls,
        payload: dict[str, Any],
        *,
        site_id: str = "",
    ) -> list[SharePointDriveSchema]:
        """Parse Graph drive collection JSON into drive models."""
        items = payload.get("value", [])
        if not isinstance(items, list):
            return []
        return [
            cls.from_dict(item, site_id=site_id)
            for item in items
            if isinstance(item, dict)
        ]



@dataclass(slots=True)
class SharePointListDrivePair:
    """Correlated list metadata + its backing drive (for ingestion storage)."""

    list: SharePointListSchema
    drive: SharePointDriveSchema

    @property
    def list_id(self) -> str:
        return self.list.id

    @property
    def drive_id(self) -> str:
        return self.drive.id


def _file_extension(name: str, *, is_file: bool) -> str:
    """Return lowercase extension without dot (e.g. ``pdf``), empty for folders."""
    if not is_file or not name:
        return ""
    if "." not in name:
        return ""
    # Handle names like ``archive.tar.gz`` → ``gz`` (last segment).
    ext = name.rsplit(".", 1)[-1].strip().lower()
    return ext if ext and ext != name.lower() else ""


@dataclass(slots=True)
class SharePointDriveItem:
    """File or folder item from Graph ``/drives/{id}/root/children``.

    ``extension`` is populated for files so downstream cleaning/chunking
    strategies can branch (e.g. ``pdf`` vs ``docx`` vs ``py``).
    ``relative_path`` is the path from drive root (useful when recursing folders).
    """

    id: str
    name: str
    web_url: str = ""
    size: int | None = None
    created_date_time: str = ""
    last_modified_date_time: str = ""
    is_file: bool = False
    is_folder: bool = False
    mime_type: str = ""
    extension: str = ""
    parent_drive_id: str = ""
    relative_path: str = ""
    child_count: int | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        drive_id: str = "",
        relative_path: str = "",
    ) -> SharePointDriveItem:
        """Parse a Graph driveItem resource into a dataclass."""
        name = _as_str(payload.get("name"))
        file_meta = payload.get("file") or {}
        folder_meta = payload.get("folder") or {}
        is_file = bool(file_meta) or ("file" in payload and payload.get("file") is not None)
        # Graph uses presence of ``file`` / ``folder`` objects to discriminate.
        is_folder = bool(folder_meta) or ("folder" in payload and payload.get("folder") is not None)
        if not is_file and not is_folder:
            # Fallback: treat as file when name has an extension.
            is_file = bool(_file_extension(name, is_file=True))
            is_folder = not is_file

        mime_type = _as_str(file_meta.get("mimeType")) if isinstance(file_meta, dict) else ""
        child_count = None
        if isinstance(folder_meta, dict) and "childCount" in folder_meta:
            raw_count = folder_meta.get("childCount")
            child_count = int(raw_count) if raw_count is not None else None

        item_path = relative_path or name

        return cls(
            id=_as_str(payload.get("id")),
            name=name,
            web_url=_as_str(payload.get("webUrl")),
            size=payload.get("size") if isinstance(payload.get("size"), int) else None,
            created_date_time=_as_str(payload.get("createdDateTime")),
            last_modified_date_time=_as_str(payload.get("lastModifiedDateTime")),
            is_file=is_file,
            is_folder=is_folder,
            mime_type=mime_type,
            extension=_file_extension(name, is_file=is_file),
            parent_drive_id=drive_id,
            relative_path=item_path,
            child_count=child_count,
            raw=dict(payload),
        )

    @classmethod
    def from_graph_collection(
        cls,
        payload: dict[str, Any],
        *,
        drive_id: str = "",
        parent_path: str = "",
    ) -> list[SharePointDriveItem]:
        """Parse Graph children collection JSON into drive item models."""
        items = payload.get("value", [])
        if not isinstance(items, list):
            return []
        result: list[SharePointDriveItem] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = _as_str(item.get("name"))
            relative_path = f"{parent_path}/{name}".strip("/") if parent_path else name
            result.append(
                cls.from_dict(
                    item,
                    drive_id=drive_id,
                    relative_path=relative_path,
                )
            )
        return result

    @property
    def is_supported_document(self) -> bool:
        """Heuristic: common document types useful for knowledge ingestion."""
        return self.is_file and self.extension in {
            "pdf",
            "doc",
            "docx",
            "xls",
            "xlsx",
            "ppt",
            "pptx",
            "txt",
            "md",
            "csv",
            "json",
            "xml",
            "html",
            "htm",
            "py",
            "js",
            "ts",
            "java",
            "cs",
        }
