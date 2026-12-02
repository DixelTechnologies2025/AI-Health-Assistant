# metadata_search.py - Enhanced metadata search with advanced filtering, pagination, and analytics

import logging
from functools import lru_cache
from typing import Any, Optional
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document

from backend import store
from backend.chat.documents import to_document
from backend.models import MetadataFilters

logger = logging.getLogger(__name__)


# ==========================================================
# SEARCH CONFIGURATION
# ==========================================================

class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"


class SortField(str, Enum):
    FILENAME = "fileName"
    PAGE = "page"
    CHUNK_INDEX = "chunkIndex"
    YEAR = "year"
    DOCTYPE = "docType"
    DEPARTMENT = "department"


@dataclass
class SearchOptions:
    """Options for metadata search."""
    limit: int = 50
    offset: int = 0
    sort_by: SortField = SortField.FILENAME
    sort_order: SortOrder = SortOrder.ASC
    include_score: bool = False


@dataclass
class SearchResult:
    """Structured search result with metadata."""
    documents: list[Document]
    total_count: int
    filtered_count: int
    options: SearchOptions
    facets: dict[str, list[dict]]  # Faceted counts for UI filters


# ==========================================================
# FILTER VALIDATION & ENHANCEMENT
# ==========================================================

def _validate_filters(filters: MetadataFilters) -> MetadataFilters:
    """Validate and normalize filter values against known values."""
    known = get_known_values()
    
    # Validate department
    if filters.department and filters.department not in known.get("department", []):
        logger.warning(f"Unknown department filter: {filters.department}")
    
    # Validate docType
    if filters.docType and filters.docType not in known.get("docType", []):
        logger.warning(f"Unknown docType filter: {filters.docType}")
    
    # Validate year
    if filters.year and filters.year not in known.get("year", []):
        logger.warning(f"Unknown year filter: {filters.year}")
    
    # Validate fileName (warn but allow - might be partial match)
    if filters.fileName:
        known_files = known.get("fileName", [])
        if known_files and filters.fileName not in known_files:
            # Check if it's a partial match
            matches = [f for f in known_files if filters.fileName.lower() in f.lower()]
            if not matches:
                logger.warning(f"FileName filter may not match any documents: {filters.fileName}")
    
    return filters


def _build_advanced_where(filters: MetadataFilters) -> dict:
    """Build advanced where clause for store query."""
    where = {}
    
    if filters.department:
        where["department"] = filters.department
    
    if filters.docType:
        where["docType"] = filters.docType
    
    if filters.year:
        where["year"] = filters.year
    
    if filters.fileName:
        where["fileName"] = filters.fileName
    
    if filters.keyword:
        # For keyword, we'll do post-filtering since store may not support full-text
        pass
    
    return where


# ==========================================================
# MAIN SEARCH FUNCTIONS
# ==========================================================

def metadata_search(filters: MetadataFilters, options: Optional[SearchOptions] = None) -> SearchResult | list[Document]:
    """
    Enhanced metadata search with pagination, sorting, and faceting.
    
    Args:
        filters: Metadata filters to apply
        options: Search options (pagination, sorting, etc.)
    
    Returns:
        SearchResult with documents, counts, and facets (if options provided)
        or list[Document] for backward compatibility
    """
    options = options or SearchOptions()
    filters = _validate_filters(filters)
    
    logger.info(f"Metadata search: filters={filters.model_dump()}, options={options}")
    
    # Get all matching items from store
    where = _build_advanced_where(filters)
    all_items = store.filter_search(where)
    
    # Apply keyword filter if provided (post-filtering)
    if filters.keyword:
        keyword_lower = filters.keyword.lower()
        all_items = [
            item for item in all_items
            if keyword_lower in (item.get("text", "").lower())
        ]
    
    total_count = len(all_items)
    
    # Sort items
    reverse = options.sort_order == SortOrder.DESC
    sort_key_map = {
        SortField.FILENAME: lambda x: x.get("fileName", ""),
        SortField.PAGE: lambda x: x.get("page", 0),
        SortField.CHUNK_INDEX: lambda x: x.get("chunkIndex", 0),
        SortField.YEAR: lambda x: x.get("year", 0),
        SortField.DOCTYPE: lambda x: x.get("docType", ""),
        SortField.DEPARTMENT: lambda x: x.get("department", ""),
    }
    sort_key = sort_key_map.get(options.sort_by, lambda x: x.get("fileName", ""))
    all_items.sort(key=sort_key, reverse=reverse)
    
    # Apply pagination
    start = options.offset
    end = start + options.limit
    paginated_items = all_items[start:end]
    
    # Convert to documents
    documents = [
        to_document(item, source="metadata")
        for item in paginated_items
    ]
    
    # Generate facets for UI
    facets = _generate_facets(all_items)
    
    return SearchResult(
        documents=documents,
        total_count=total_count,
        filtered_count=len(paginated_items),
        options=options,
        facets=facets,
    )


def metadata_search_simple(filters: MetadataFilters) -> list[Document]:
    """
    Simple metadata search (backward compatible).
    Returns just the document list.
    """
    if isinstance(filters, dict):
        filters = MetadataFilters(**filters)
    
    where = _build_advanced_where(filters)
    items = store.filter_search(where)
    
    if filters.keyword:
        keyword_lower = filters.keyword.lower()
        items = [
            item for item in items
            if keyword_lower in (item.get("text", "").lower())
        ]
    
    return [to_document(item, source="metadata") for item in items]


def _generate_facets(items: list[dict]) -> dict[str, list[dict]]:
    """Generate facet counts for UI filter panels."""
    facets = {
        "department": {},
        "docType": {},
        "year": {},
        "fileName": {},
    }
    
    for item in items:
        meta = item.get("metadata", {})
        
        dept = meta.get("department")
        if dept:
            facets["department"][dept] = facets["department"].get(dept, 0) + 1
        
        dtype = meta.get("docType")
        if dtype:
            facets["docType"][dtype] = facets["docType"].get(dtype, 0) + 1
        
        year = meta.get("year")
        if year:
            facets["year"][year] = facets["year"].get(year, 0) + 1
        
        fname = meta.get("fileName")
        if fname:
            facets["fileName"][fname] = facets["fileName"].get(fname, 0) + 1
    
    # Convert to sorted list of {value, count}
    result = {}
    for key, counts in facets.items():
        result[key] = [
            {"value": k, "count": v}
            for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        ]
    
    return result


# ==========================================================
# SPECIALIZED SEARCH FUNCTIONS
# ==========================================================

def search_by_document_type(
    doc_type: str,
    department: str = "health",
    options: Optional[SearchOptions] = None,
) -> SearchResult:
    """Search for all documents of a specific type."""
    filters = MetadataFilters(department=department, docType=doc_type)
    return metadata_search(filters, options)


def search_by_file(
    file_name: str,
    options: Optional[SearchOptions] = None,
) -> SearchResult:
    """Search for all chunks from a specific file."""
    filters = MetadataFilters(fileName=file_name)
    return metadata_search(filters, options)


def search_by_year(
    year: int,
    department: str = "health",
    options: Optional[SearchOptions] = None,
) -> SearchResult:
    """Search for all documents from a specific year."""
    filters = MetadataFilters(department=department, year=year)
    return metadata_search(filters, options)


def search_by_department(
    department: str,
    options: Optional[SearchOptions] = None,
) -> SearchResult:
    """Search for all documents in a department."""
    filters = MetadataFilters(department=department)
    return metadata_search(filters, options)


def search_recent_documents(
    limit: int = 10,
    department: str = "health",
) -> list[Document]:
    """Get most recently added documents (by year, then filename)."""
    options = SearchOptions(
        limit=limit,
        sort_by=SortField.YEAR,
        sort_order=SortOrder.DESC,
    )
    result = search_by_department(department, options)
    return result.documents


def get_document_chunks(file_name: str) -> list[Document]:
    """Get all chunks for a specific document in order."""
    options = SearchOptions(
        limit=1000,
        sort_by=SortField.CHUNK_INDEX,
        sort_order=SortOrder.ASC,
    )
    result = search_by_file(file_name, options)
    return result.documents


# ==========================================================
# KNOWN VALUES CACHING
# ==========================================================

@lru_cache(maxsize=1)
def get_known_values() -> dict[str, list]:
    """
    Get all distinct values for each filterable field.
    Cached for the life of the process.
    """
    return {
        name: store.distinct_values(name)
        for name in ["department", "docType", "year", "fileName"]
    }


def refresh_known_values() -> dict[str, list]:
    """Force refresh of known values cache."""
    get_known_values.cache_clear()
    return get_known_values()


def get_filter_suggestions(
    field: str,
    prefix: str = "",
    limit: int = 10,
) -> list[str]:
    """Get filter value suggestions for autocomplete."""
    known = get_known_values()
    values = known.get(field, [])
    
    if prefix:
        prefix_lower = prefix.lower()
        values = [v for v in values if str(v).lower().startswith(prefix_lower)]
    
    return values[:limit]


# ==========================================================
# SEARCH ANALYTICS
# ==========================================================

_search_analytics = {
    "total_searches": 0,
    "filter_usage": {
        "department": 0,
        "docType": 0,
        "year": 0,
        "fileName": 0,
        "keyword": 0,
    },
    "avg_results": 0,
    "empty_results": 0,
}


def _track_search(filters: MetadataFilters, result_count: int) -> None:
    """Track search analytics."""
    global _search_analytics
    _search_analytics["total_searches"] += 1
    
    if filters.department:
        _search_analytics["filter_usage"]["department"] += 1
    if filters.docType:
        _search_analytics["filter_usage"]["docType"] += 1
    if filters.year:
        _search_analytics["filter_usage"]["year"] += 1
    if filters.fileName:
        _search_analytics["filter_usage"]["fileName"] += 1
    if filters.keyword:
        _search_analytics["filter_usage"]["keyword"] += 1
    
    # Update running average
    n = _search_analytics["total_searches"]
    prev_avg = _search_analytics["avg_results"]
    _search_analytics["avg_results"] = ((n - 1) * prev_avg + result_count) / n
    
    if result_count == 0:
        _search_analytics["empty_results"] += 1


def get_search_analytics() -> dict:
    """Get search analytics."""
    return _search_analytics.copy()


def reset_search_analytics() -> None:
    """Reset search analytics."""
    global _search_analytics
    _search_analytics = {
        "total_searches": 0,
        "filter_usage": {
            "department": 0,
            "docType": 0,
            "year": 0,
            "fileName": 0,
            "keyword": 0,
        },
        "avg_results": 0,
        "empty_results": 0,
    }


# ==========================================================
# EXPORT FUNCTIONALITY
# ==========================================================

def export_search_results(
    filters: MetadataFilters,
    format: str = "json",
    max_docs: int = 1000,
) -> str:
    """
    Export search results to various formats.
    
    Args:
        filters: Search filters
        format: Output format (json, csv, txt)
        max_docs: Maximum documents to export
    """
    options = SearchOptions(limit=max_docs, sort_by=SortField.FILENAME)
    result = metadata_search(filters, options)
    
    if format == "json":
        import json
        return json.dumps({
            "filters": filters.model_dump(),
            "total_count": result.total_count,
            "documents": [
                {
                    "fileName": d.metadata.get("fileName"),
                    "page": d.metadata.get("page"),
                    "chunkIndex": d.metadata.get("chunkIndex"),
                    "docType": d.metadata.get("docType"),
                    "department": d.metadata.get("department"),
                    "year": d.metadata.get("year"),
                    "content": d.page_content,
                }
                for d in result.documents
            ],
        }, indent=2, ensure_ascii=False)
    
    elif format == "csv":
        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["fileName", "page", "chunkIndex", "docType", "department", "year", "content"])
        for d in result.documents:
            writer.writerow([
                d.metadata.get("fileName", ""),
                d.metadata.get("page", ""),
                d.metadata.get("chunkIndex", ""),
                d.metadata.get("docType", ""),
                d.metadata.get("department", ""),
                d.metadata.get("year", ""),
                d.page_content.replace("\n", " ")[:1000],
            ])
        return output.getvalue()
    
    elif format == "txt":
        lines = []
        for d in result.documents:
            lines.append(f"=== {d.metadata.get('fileName')} (p{d.metadata.get('page')}) ===")
            lines.append(d.page_content)
            lines.append("")
        return "\n".join(lines)
    
    else:
        raise ValueError(f"Unsupported export format: {format}")


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Enums
    "SortOrder",
    "SortField",
    # Data classes
    "SearchOptions",
    "SearchResult",
    # Main functions
    "metadata_search",
    "metadata_search_simple",
    # Specialized searches
    "search_by_document_type",
    "search_by_file",
    "search_by_year",
    "search_by_department",
    "search_recent_documents",
    "get_document_chunks",
    # Known values
    "get_known_values",
    "refresh_known_values",
    "get_filter_suggestions",
    # Analytics
    "get_search_analytics",
    "reset_search_analytics",
    # Export
    "export_search_results",
]