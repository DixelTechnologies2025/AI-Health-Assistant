# excel_logger.py - Excel logging with rotation and async support

from pathlib import Path
import asyncio
import gzip
import json
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any, Optional
from dataclasses import dataclass, asdict
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter


# ==========================================================
# CONFIGURATION
# ==========================================================

LOG_DIR = Path(__file__).resolve().parent
EXCEL_FILE = LOG_DIR / "chatbot_logs.xlsx"
BACKUP_FILE = LOG_DIR / "chatbot_logs_backup.xlsx"
ARCHIVE_DIR = LOG_DIR / "archive"
JSON_BACKUP_DIR = LOG_DIR / "json_backups"

# Rotation settings
ROTATION = "daily"  # "daily", "weekly", "monthly"
MAX_ROWS_PER_FILE = 50000
COMPRESS_AFTER_DAYS = 7

# Column headings
HEADERS = [
    "Date & Time",
    "Conversation ID",
    "User Question",
    "AI Answer",
    "Response Time (Seconds)",
    "Input Tokens",
    "Output Tokens",
    "Total Tokens",
    "AI Model",
    "Status",
]

# Column widths for better readability
COLUMN_WIDTHS = {
    "Date & Time": 20,
    "Conversation ID": 36,
    "User Question": 60,
    "AI Answer": 80,
    "Response Time (Seconds)": 18,
    "Input Tokens": 14,
    "Output Tokens": 14,
    "Total Tokens": 14,
    "AI Model": 30,
    "Status": 15,
}

# Styles
HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
HEADER_ALIGNMENT = Alignment(horizontal="center", vertical="center", wrap_text=True)
CELL_ALIGNMENT = Alignment(vertical="top", wrap_text=True)

# Thread safety
excel_lock = Lock()
_async_queue: Queue = Queue()
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="excel_logger")
_async_running = False


# ==========================================================
# DATA CLASSES
# ==========================================================

@dataclass
class LogEntry:
    """Structured log entry."""
    timestamp: str
    conversation_id: Optional[str]
    question: str
    answer: str
    response_time: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: Optional[str]
    status: str
    
    def to_row(self) -> list:
        return [
            self.timestamp,
            self.conversation_id,
            self.question,
            self.answer,
            round(self.response_time, 2),
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.model,
            self.status,
        ]
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LogMetrics:
    """Aggregated metrics for a time period."""
    total_interactions: int = 0
    successful: int = 0
    blocked: int = 0
    errors: int = 0
    avg_response_time: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    unique_conversations: int = 0
    unique_users: int = 0  # Would need user ID tracking
    
    def to_dict(self) -> dict:
        return asdict(self)


# ==========================================================
# CORE LOGGING FUNCTIONS
# ==========================================================

def _get_current_file() -> Path:
    """Get the current log file based on rotation setting."""
    now = datetime.now()
    
    if ROTATION == "daily":
        suffix = now.strftime("%Y-%m-%d")
    elif ROTATION == "weekly":
        # ISO week: year-Wweek
        suffix = now.strftime("%Y-W%W")
    elif ROTATION == "monthly":
        suffix = now.strftime("%Y-%m")
    else:
        suffix = "current"
    
    return LOG_DIR / f"chatbot_logs_{suffix}.xlsx"


def _get_json_backup_file() -> Path:
    """Get the current JSON backup file."""
    now = datetime.now()
    suffix = now.strftime("%Y-%m-%d")
    JSON_BACKUP_DIR.mkdir(exist_ok=True)
    return JSON_BACKUP_DIR / f"chatbot_logs_{suffix}.jsonl"


def _initialize_workbook(file_path: Path) -> Workbook:
    """Create new workbook with headers and formatting."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Chatbot Logs"
    
    # Add headers
    sheet.append(HEADERS)
    
    # Style headers
    for col_idx, header in enumerate(HEADERS, 1):
        cell = sheet.cell(row=1, column=col_idx)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGNMENT
        # Set column width
        sheet.column_dimensions[get_column_letter(col_idx)].width = COLUMN_WIDTHS.get(header, 20)
    
    # Freeze header row
    sheet.freeze_panes = "A2"
    
    # Auto-filter
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(HEADERS))}1"
    
    workbook.save(file_path)
    return workbook


def _append_row_to_file(file_path: Path, row: list) -> bool:
    """Append a row to Excel file, creating if needed."""
    try:
        if file_path.exists():
            workbook = load_workbook(file_path)
            sheet = workbook.active
            
            # Check if rotation needed (too many rows)
            if sheet.max_row > MAX_ROWS_PER_FILE:
                workbook.close()
                return _rotate_and_append(file_path, row)
        else:
            workbook = _initialize_workbook(file_path)
            sheet = workbook.active
        
        sheet.append(row)
        
        # Style data cells
        row_num = sheet.max_row
        for col_idx in range(1, len(HEADERS) + 1):
            cell = sheet.cell(row=row_num, column=col_idx)
            cell.alignment = CELL_ALIGNMENT
        
        workbook.save(file_path)
        workbook.close()
        return True
        
    except PermissionError:
        raise
    except Exception as e:
        logging.error(f"Excel append error: {e}")
        if 'workbook' in locals():
            try:
                workbook.close()
            except:
                pass
        raise


def _rotate_and_append(old_file: Path, row: list) -> bool:
    """Rotate log file when it gets too large."""
    # Archive old file
    ARCHIVE_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_name = f"chatbot_logs_archived_{timestamp}.xlsx"
    archive_path = ARCHIVE_DIR / archive_name
    
    try:
        shutil.move(str(old_file), str(archive_path))
        logging.info(f"Rotated log file to {archive_path}")
    except Exception as e:
        logging.warning(f"Could not rotate log file: {e}")
    
    # Create new file and append
    workbook = _initialize_workbook(old_file)
    sheet = workbook.active
    sheet.append(row)
    workbook.save(old_file)
    workbook.close()
    return True


def _write_json_backup(entry: LogEntry) -> None:
    """Write log entry to JSONL backup file."""
    try:
        json_file = _get_json_backup_file()
        with open(json_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    except Exception as e:
        logging.error(f"JSON backup error: {e}")


def _compress_old_files() -> None:
    """Compress log files older than COMPRESS_AFTER_DAYS."""
    cutoff = datetime.now() - timedelta(days=COMPRESS_AFTER_DAYS)
    
    for file_path in LOG_DIR.glob("chatbot_logs_*.xlsx"):
        try:
            # Extract date from filename
            stem = file_path.stem
            if "archived" in stem:
                continue
            
            # Try to parse date from filename
            date_str = stem.replace("chatbot_logs_", "")
            file_date = datetime.strptime(date_str, "%Y-%m-%d")  # Adjust format as needed
            
            if file_date < cutoff:
                gz_path = file_path.with_suffix(".xlsx.gz")
                with open(file_path, "rb") as f_in:
                    with gzip.open(gz_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                file_path.unlink()
                logging.info(f"Compressed {file_path} to {gz_path}")
        except Exception as e:
            logging.debug(f"Could not compress {file_path}: {e}")


# ==========================================================
# PUBLIC LOGGING FUNCTIONS
# ==========================================================

def log_chat_interaction(
    question: str,
    answer: str,
    response_time: float,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    model: Optional[str] = None,
    status: str = "success",
    conversation_id: Optional[str] = None,
) -> bool:
    """
    Save one completed chatbot interaction to Excel.
    Thread-safe with automatic backup on lock.
    """
    # Prepare entry
    in_tok = input_tokens if input_tokens is not None else 0
    out_tok = output_tokens if output_tokens is not None else 0
    total_tokens = in_tok + out_tok
    
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    entry = LogEntry(
        timestamp=current_time,
        conversation_id=conversation_id,
        question=question,
        answer=answer,
        response_time=response_time,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=total_tokens,
        model=model,
        status=status,
    )
    
    row = entry.to_row()
    
    with excel_lock:
        try:
            # Write to main Excel file
            current_file = _get_current_file()
            _append_row_to_file(current_file, row)
            
            # Write JSON backup (async-friendly)
            _write_json_backup(entry)
            
            return True
            
        except PermissionError:
            # Main Excel file is open/locked; write to backup so no log is lost
            try:
                _append_row_to_file(BACKUP_FILE, row)
                _write_json_backup(entry)
                logging.warning(f"Main Excel file locked; saved row to {BACKUP_FILE.name}")
                return True
            except Exception as backup_error:
                logging.error(f"Excel backup logging error: {backup_error}")
                return False
                
        except Exception as error:
            logging.error(f"Excel logging error: {error}")
            return False


async def log_chat_interaction_async(
    question: str,
    answer: str,
    response_time: float,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    model: Optional[str] = None,
    status: str = "success",
    conversation_id: Optional[str] = None,
) -> bool:
    """Async version of log_chat_interaction using thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        _executor,
        log_chat_interaction,
        question, answer, response_time,
        input_tokens, output_tokens,
        model, status, conversation_id
    )


def start_async_logging() -> None:
    """Start async logging worker (call on app startup)."""
    global _async_running
    _async_running = True
    logging.info("Async Excel logging started")


def stop_async_logging() -> None:
    """Stop async logging worker (call on app shutdown)."""
    global _async_running
    _async_running = False
    _executor.shutdown(wait=True)
    logging.info("Async Excel logging stopped")


# ==========================================================
# QUERY & ANALYTICS FUNCTIONS
# ==========================================================

def get_logs(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    conversation_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 1000,
    offset: int = 0,
) -> list[LogEntry]:
    """
    Query logs from JSON backups (faster than Excel for reading).
    """
    results = []
    
    # Determine which JSON files to read
    json_files = []
    if start_date and end_date:
        current = start_date
        while current <= end_date:
            suffix = current.strftime("%Y-%m-%d")
            json_file = JSON_BACKUP_DIR / f"chatbot_logs_{suffix}.jsonl"
            if json_file.exists():
                json_files.append(json_file)
            current += timedelta(days=1)
    else:
        # Read all JSON files, most recent first
        json_files = sorted(JSON_BACKUP_DIR.glob("chatbot_logs_*.jsonl"), reverse=True)
    
    for json_file in json_files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                for line in f:
                    if len(results) >= limit + offset:
                        break
                    
                    entry_data = json.loads(line.strip())
                    entry = LogEntry(**entry_data)
                    
                    # Apply filters
                    if conversation_id and entry.conversation_id != conversation_id:
                        continue
                    if status and entry.status != status:
                        continue
                    
                    if offset > 0:
                        offset -= 1
                        continue
                    
                    results.append(entry)
                    
        except Exception as e:
            logging.error(f"Error reading {json_file}: {e}")
    
    return results[:limit]


def get_conversation_logs(conversation_id: str) -> list[LogEntry]:
    """Get all logs for a specific conversation."""
    return get_logs(conversation_id=conversation_id, limit=10000)


def get_metrics(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> LogMetrics:
    """Calculate aggregated metrics for a time period."""
    logs = get_logs(start_date=start_date, end_date=end_date, limit=100000)
    
    if not logs:
        return LogMetrics()
    
    metrics = LogMetrics()
    metrics.total_interactions = len(logs)
    metrics.successful = sum(1 for l in logs if l.status == "success")
    metrics.blocked = sum(1 for l in logs if "blocked" in l.status)
    metrics.errors = sum(1 for l in logs if l.status == "error")
    
    if logs:
        metrics.avg_response_time = sum(l.response_time for l in logs) / len(logs)
    
    metrics.total_input_tokens = sum(l.input_tokens for l in logs)
    metrics.total_output_tokens = sum(l.output_tokens for l in logs)
    metrics.total_tokens = sum(l.total_tokens for l in logs)
    metrics.unique_conversations = len(set(l.conversation_id for l in logs if l.conversation_id))
    
    return metrics


def get_daily_stats(days: int = 30) -> list[dict]:
    """Get daily statistics for the last N days."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    logs = get_logs(start_date=start_date, end_date=end_date, limit=100000)
    
    # Group by date
    daily: dict[str, LogMetrics] = {}
    for log in logs:
        date_key = log.timestamp.split(" ")[0]
        if date_key not in daily:
            daily[date_key] = LogMetrics()
        
        m = daily[date_key]
        m.total_interactions += 1
        if log.status == "success":
            m.successful += 1
        elif "blocked" in log.status:
            m.blocked += 1
        elif log.status == "error":
            m.errors += 1
        m.total_input_tokens += log.input_tokens
        m.total_output_tokens += log.output_tokens
        m.total_tokens += log.total_tokens
    
    # Calculate averages
    result = []
    for date_str, metrics in sorted(daily.items()):
        if metrics.total_interactions > 0:
            # We'd need to recalc avg from raw logs for accuracy
            pass
        result.append({
            "date": date_str,
            **metrics.to_dict(),
        })
    
    return result


# ==========================================================
# EXPORT FUNCTIONS
# ==========================================================

def export_logs_to_csv(
    output_path: Path,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    conversation_id: Optional[str] = None,
) -> int:
    """Export logs to CSV for analysis."""
    import csv
    
    logs = get_logs(start_date=start_date, end_date=end_date, 
                    conversation_id=conversation_id, limit=100000)
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)
        for log in logs:
            writer.writerow(log.to_row())
    
    return len(logs)


def export_logs_to_json(
    output_path: Path,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> int:
    """Export logs to JSON."""
    logs = get_logs(start_date=start_date, end_date=end_date, limit=100000)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([log.to_dict() for log in logs], f, indent=2, ensure_ascii=False)
    
    return len(logs)


# ==========================================================
# MAINTENANCE FUNCTIONS
# ==========================================================

def run_maintenance() -> dict:
    """Run maintenance tasks: compression, cleanup, stats."""
    results = {
        "compressed_files": 0,
        "cleaned_files": 0,
        "errors": [],
    }
    
    try:
        # Compress old files
        _compress_old_files()
        results["compressed_files"] = len(list(ARCHIVE_DIR.glob("*.gz")))
    except Exception as e:
        results["errors"].append(f"Compression error: {e}")
    
    try:
        # Clean up very old archive files (keep last 90 days)
        cutoff = datetime.now() - timedelta(days=90)
        for archive_file in ARCHIVE_DIR.glob("*.xlsx"):
            try:
                # Parse timestamp from filename
                stem = archive_file.stem
                if "archived_" in stem:
                    ts_str = stem.split("archived_")[1]
                    file_date = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
                    if file_date < cutoff:
                        archive_file.unlink()
                        results["cleaned_files"] += 1
            except Exception:
                pass
    except Exception as e:
        results["errors"].append(f"Cleanup error: {e}")
    
    return results


def get_log_summary() -> dict:
    """Get summary of all log files."""
    summary = {
        "current_file": str(_get_current_file()),
        "current_file_exists": _get_current_file().exists(),
        "backup_file_exists": BACKUP_FILE.exists(),
        "archive_count": len(list(ARCHIVE_DIR.glob("*.xlsx"))) if ARCHIVE_DIR.exists() else 0,
        "json_backup_count": len(list(JSON_BACKUP_DIR.glob("*.jsonl"))) if JSON_BACKUP_DIR.exists() else 0,
        "total_size_mb": 0,
    }
    
    # Calculate total size
    for file_path in LOG_DIR.rglob("*.xlsx"):
        try:
            summary["total_size_mb"] += file_path.stat().st_size / (1024 * 1024)
        except Exception:
            pass
    
    summary["total_size_mb"] = round(summary["total_size_mb"], 2)
    
    return summary


# ==========================================================
# INITIALIZATION
# ==========================================================

def initialize_logging() -> None:
    """Initialize logging system (call on app startup)."""
    # Ensure directories exist
    LOG_DIR.mkdir(exist_ok=True)
    ARCHIVE_DIR.mkdir(exist_ok=True)
    JSON_BACKUP_DIR.mkdir(exist_ok=True)
    
    # Ensure current log file exists
    current_file = _get_current_file()
    if not current_file.exists():
        _initialize_workbook(current_file)
    
    # Start async logging
    start_async_logging()
    
    logging.info(f"Excel logging initialized. Current file: {current_file}")


def shutdown_logging() -> None:
    """Shutdown logging system (call on app shutdown)."""
    stop_async_logging()
    logging.info("Excel logging shutdown complete")


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Main functions
    "log_chat_interaction",
    "log_chat_interaction_async",
    # Lifecycle
    "initialize_logging",
    "shutdown_logging",
    "start_async_logging",
    "stop_async_logging",
    # Query & Analytics
    "get_logs",
    "get_conversation_logs",
    "get_metrics",
    "get_daily_stats",
    # Export
    "export_logs_to_csv",
    "export_logs_to_json",
    # Maintenance
    "run_maintenance",
    "get_log_summary",
    # Data classes
    "LogEntry",
    "LogMetrics",
    # Constants
    "HEADERS",
    "ROTATION",
]