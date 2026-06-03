from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential


API_VERSION = "2025-11-01"
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_FINANCE_ANALYZER_ID = "finance_semantic_v1"
DEFAULT_FINANCE_V3_ANALYZER_ID = "finance_semantic_v3"
DEFAULT_LAYOUT_FIGURE_ANALYZER_ID = "layout_figures_v1"
DEFAULT_COMPLETION_MODEL = "gpt-5.2"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
COMPLETION_MODEL_ENV = "AZURE_CONTENT_UNDERSTANDING_COMPLETION_MODEL"
EMBEDDING_MODEL_ENV = "AZURE_CONTENT_UNDERSTANDING_EMBEDDING_MODEL"


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.is_file():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv(ROOT_DIR / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze one file from ./data with Azure Content Understanding and "
            "write JSON and markdown outputs to ./results."
        )
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="File name or path under ./data, for example 'JPM Q1 2024.pdf'.",
    )
    parser.add_argument(
        "--list-analyzers",
        action="store_true",
        help=(
            "List custom analyzers in the Content Understanding resource and "
            "show base analyzer, model mappings, and customizations."
        ),
    )
    parser.add_argument(
        "--include-prebuilt",
        action="store_true",
        help=(
            "When used with --list-analyzers, include prebuilt analyzers in "
            "the output."
        ),
    )
    parser.add_argument(
        "--analyzer",
        default="prebuilt-layout",
        help=(
            "Analyzer ID to run. Use a prebuilt analyzer such as prebuilt-layout "
            "or your own custom analyzer ID. Default: prebuilt-layout"
        ),
    )
    parser.add_argument(
        "--figures",
        choices=("keep", "on", "off"),
        default="keep",
        help=(
            "Expected analyzer figure-analysis setting. Figure analysis is an "
            "analyzer configuration, not a per-request flag. Default: keep"
        ),
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=2.0,
        help="Seconds to wait between result polls. Default: 2.0",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=300,
        help="Maximum time to wait for completion. Default: 300",
    )
    parser.add_argument(
        "--processing-location",
        choices=("global", "geography", "dataZone"),
        default="global",
        help="Optional processing location query parameter. Default: global",
    )
    parser.add_argument(
        "--ensure-finance-analyzer",
        action="store_true",
        help=(
            "Create or update a semantic finance custom analyzer before analyzing. "
            "The analyzer ID comes from --analyzer."
        ),
    )
    parser.add_argument(
        "--ensure-finance-v3-analyzer",
        action="store_true",
        help=(
            "Create or update a weekly-market finance custom analyzer with an "
            "expanded schema. If --analyzer is not set, defaults to "
            f"{DEFAULT_FINANCE_V3_ANALYZER_ID}."
        ),
    )
    parser.add_argument(
        "--ensure-layout-figure-analyzer",
        action="store_true",
        help=(
            "Create or update a layout-focused custom analyzer with "
            "enableFigureAnalysis and enableFigureDescription set to true. "
            "The analyzer ID comes from --analyzer."
        ),
    )
    parser.add_argument(
        "--completion-model",
        default=os.environ.get(COMPLETION_MODEL_ENV, DEFAULT_COMPLETION_MODEL),
        help=(
            "Completion model name for --ensure-finance-analyzer. "
            "Default: from AZURE_CONTENT_UNDERSTANDING_COMPLETION_MODEL "
            f"or {DEFAULT_COMPLETION_MODEL}"
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get(EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL),
        help=(
            "Embedding model name for --ensure-finance-analyzer. "
            "Default: from AZURE_CONTENT_UNDERSTANDING_EMBEDDING_MODEL "
            f"or {DEFAULT_EMBEDDING_MODEL}"
        ),
    )
    return parser.parse_args()


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    raise SystemExit(f"Missing environment variable: {name}")


def normalize_model_name(value: str) -> str:
    return "-".join(value.strip().split())


def normalize_optional_model_name(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = normalize_model_name(value)
    if normalized.lower() in {"", "none", "null"}:
        return None
    return normalized


def normalize_analyzer_id(value: str) -> str:
    raw = value.strip()
    if not raw:
        raise SystemExit("Analyzer ID cannot be empty.")

    # Preserve official prebuilt IDs as-is (for example: prebuilt-layout,
    # prebuilt-documentSearch). Normalizing these breaks lookups.
    if raw.lower().startswith("prebuilt-"):
        return raw

    # Normalize custom analyzer IDs to a safe format for creation/update.
    normalized = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized:
        raise SystemExit("Analyzer ID cannot be empty after normalization.")
    return normalized


def is_reserved_prebuilt_id(analyzer_id: str) -> bool:
    # Reserved prebuilt prefix is not allowed for user-created analyzer IDs.
    lowered = analyzer_id.lower()
    return lowered == "prebuilt" or lowered.startswith("prebuilt_") or lowered.startswith("prebuilt-")


def ensure_data_file(user_value: str) -> Path:
    candidate = Path(user_value)
    if not candidate.is_absolute():
        candidate = (DATA_DIR / candidate).resolve()
    else:
        candidate = candidate.resolve()

    data_root = DATA_DIR.resolve()
    if data_root not in candidate.parents and candidate != data_root:
        raise SystemExit(f"Input must stay under {DATA_DIR}")
    if not candidate.is_file():
        raise SystemExit(f"Input file not found: {candidate}")
    return candidate


def detect_mime_type(file_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(file_path.name)
    return mime_type or "application/octet-stream"


def _to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return {}


def _get_error_payload(error: HttpResponseError) -> dict[str, Any] | None:
    response = getattr(error, "response", None)
    if response is None:
        return None

    try:
        payload = response.json()
        if isinstance(payload, dict):
            return payload
    except Exception:
        return None
    return None


def _message_from_http_error(error: HttpResponseError, fallback: str) -> str:
    payload = _get_error_payload(error)
    if payload:
        message = payload.get("error", {}).get("message") or json.dumps(payload)
        if str(message).strip().lower() in {"invalid request.", "invalid request"}:
            return json.dumps(payload)
        return str(message)
    if str(error).strip():
        return str(error)
    return fallback


def get_analyzer(
    client: ContentUnderstandingClient,
    analyzer_id: str,
) -> dict[str, Any]:
    analyzer = client.get_analyzer(analyzer_id=analyzer_id)
    return _to_dict(analyzer)


def get_defaults(
    client: ContentUnderstandingClient,
) -> dict[str, Any]:
    defaults = client.get_defaults()
    return _to_dict(defaults)


def ensure_model_defaults(
    client: ContentUnderstandingClient,
    completion_model: str,
    embedding_model: str | None,
    require_prebuilt_analyzer_embedding: bool = False,
    require_prebuilt_analyzer_completion_mini: bool = False,
) -> None:
    current: dict[str, str] = {}
    try:
        defaults = client.get_defaults()
        current = dict(defaults.model_deployments or {})
    except HttpResponseError as error:
        payload = _get_error_payload(error) or {}
        inner_error = payload.get("error", {}).get("innererror", {})
        if inner_error.get("code") != "DefaultsNotSet":
            message = _message_from_http_error(error, "Failed to retrieve defaults.")
            raise SystemExit(message) from error

    desired = {completion_model: completion_model}
    if require_prebuilt_analyzer_completion_mini:
        desired["prebuilt-analyzer-completion-mini"] = completion_model
    if embedding_model:
        desired[embedding_model] = embedding_model
        if require_prebuilt_analyzer_embedding:
            desired["prebuilt-analyzer-embedding"] = embedding_model

    to_update = {
        model_name: deployment_name
        for model_name, deployment_name in desired.items()
        if current.get(model_name) != deployment_name
    }
    if not to_update:
        return

    try:
        client.update_defaults(model_deployments=to_update)
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Failed to update defaults.")
        raise SystemExit(message) from error

    print("Updated Content Understanding defaults for model deployments.")


def build_finance_analyzer_definition(
    completion_model: str,
    embedding_model: str | None,
) -> dict[str, Any]:
    models: dict[str, str] = {"completion": completion_model}
    if embedding_model:
        models["embedding"] = embedding_model

    return {
        "description": "Financial extraction plus semantic checks and summary.",
        "baseAnalyzerId": "prebuilt-document",
        "models": models,
        "config": {
            "returnDetails": True,
            "estimateFieldSourceAndConfidence": True,
            "tableFormat": "html",
            "enableFigureAnalysis": True,
            "enableFigureDescription": True,
            "chartFormat": "chartJs",
        },
        "fieldSchema": {
            "fields": {
                "DocumentType": {
                    "type": "string",
                    "method": "generate",
                    "description": "Classify this financial document type.",
                },
                "VendorOrIssuer": {
                    "type": "string",
                    "method": "extract",
                    "description": "Vendor, issuer, or reporting entity.",
                },
                "InvoiceOrStatementId": {
                    "type": "string",
                    "method": "extract",
                    "description": "Invoice number, statement number, or filing identifier.",
                },
                "DocumentDate": {
                    "type": "date",
                    "method": "extract",
                    "description": "Primary date shown on the document.",
                },
                "DueDate": {
                    "type": "date",
                    "method": "extract",
                    "description": "Due date if present.",
                },
                "CurrencyCode": {
                    "type": "string",
                    "method": "extract",
                    "description": "ISO currency code if available.",
                },
                "TotalAmount": {
                    "type": "number",
                    "method": "extract",
                    "description": "Total amount due or total reported value.",
                },
                "FinancialSummary": {
                    "type": "string",
                    "method": "generate",
                    "description": (
                        "Two to three sentence semantic summary of key financial facts, "
                        "obligations, and notable trends."
                    ),
                },
                "RiskFlags": {
                    "type": "array",
                    "method": "generate",
                    "items": {"type": "string"},
                    "description": (
                        "Potential issues such as inconsistent totals, missing critical values, "
                        "or unusual terms. Return an empty array when none are found."
                    ),
                },
            }
        },
    }


def build_layout_figure_analyzer_definition() -> dict[str, Any]:
    return {
        "description": (
            "Layout-focused analyzer (prebuilt-document + enableLayout) with "
            "figure analysis and figure description enabled."
        ),
        "baseAnalyzerId": "prebuilt-document",
        "config": {
            "returnDetails": True,
            "enableLayout": True,
            "tableFormat": "html",
            "enableFigureAnalysis": True,
            "enableFigureDescription": True,
            "chartFormat": "chartJs",
        },
    }


def build_finance_v3_analyzer_definition(
    completion_model: str,
    embedding_model: str | None,
) -> dict[str, Any]:
    models: dict[str, str] = {"completion": completion_model}
    if embedding_model:
        models["embedding"] = embedding_model

    return {
        "description": (
            "Weekly market recap extraction with semantic summary, themes, "
            "and chart-focused metadata."
        ),
        "baseAnalyzerId": "prebuilt-document",
        "models": models,
        "config": {
            "returnDetails": True,
            "estimateFieldSourceAndConfidence": True,
            "tableFormat": "html",
            "enableFigureAnalysis": True,
            "enableFigureDescription": True,
            "chartFormat": "chartJs",
        },
        "fieldSchema": {
            "fields": {
                "DocumentType": {
                    "type": "string",
                    "method": "generate",
                    "description": "Classify the document type.",
                },
                "ReportTitle": {
                    "type": "string",
                    "method": "extract",
                    "description": "Main report title from the first page.",
                },
                "Publisher": {
                    "type": "string",
                    "method": "extract",
                    "description": "Publishing organization or issuer.",
                },
                "Region": {
                    "type": "string",
                    "method": "extract",
                    "description": "Primary regional market focus (for example U.S.).",
                },
                "DocumentDate": {
                    "type": "date",
                    "method": "extract",
                    "description": "As-of date shown in the report header.",
                },
                "WeekInReviewHighlights": {
                    "type": "array",
                    "method": "generate",
                    "items": {"type": "string"},
                    "description": "Key points listed under 'The week in review'.",
                },
                "WeekAheadEvents": {
                    "type": "array",
                    "method": "generate",
                    "items": {"type": "string"},
                    "description": "Upcoming events listed under 'The week ahead'.",
                },
                "ThoughtOfWeekSummary": {
                    "type": "string",
                    "method": "generate",
                    "description": "Two to four sentence summary of 'Thought of the week'.",
                },
                "FeaturedChartTopic": {
                    "type": "string",
                    "method": "extract",
                    "description": "Title or topic of the featured chart section.",
                },
                "FinancialSummary": {
                    "type": "string",
                    "method": "generate",
                    "description": (
                        "Concise narrative of major market moves, rates, and "
                        "cross-asset takeaways."
                    ),
                },
                "RiskFlags": {
                    "type": "array",
                    "method": "generate",
                    "items": {"type": "string"},
                    "description": (
                        "Potential risks, caveats, missing values, or inconsistencies. "
                        "Return an empty array when none are found."
                    ),
                },
            }
        },
    }


def ensure_finance_analyzer(
    client: ContentUnderstandingClient,
    analyzer_id: str,
    completion_model: str,
    embedding_model: str,
    poll_seconds: float,
    timeout_seconds: int,
) -> None:
    if is_reserved_prebuilt_id(analyzer_id):
        raise SystemExit(
            "--ensure-finance-analyzer requires a custom analyzer ID, not a prebuilt one. "
            "Use --analyzer finance_semantic_v1 (or another custom ID)."
        )

    completion_model = normalize_model_name(completion_model)
    embedding_model = normalize_optional_model_name(embedding_model)

    if not completion_model:
        raise SystemExit("Completion model cannot be empty for --ensure-finance-analyzer.")

    ensure_model_defaults(
        client=client,
        completion_model=completion_model,
        embedding_model=embedding_model,
        require_prebuilt_analyzer_embedding=True,
        require_prebuilt_analyzer_completion_mini=True,
    )

    definition = build_finance_analyzer_definition(completion_model, embedding_model)
    try:
        poller = client.begin_create_analyzer(
            analyzer_id=analyzer_id,
            resource=definition,
            allow_replace=True,
        )
        poll_long_running_operation(
            poller=poller,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            operation_name="analyzer create/update",
        )
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Failed to create/update analyzer.")
        raise SystemExit(message) from error


def ensure_layout_figure_analyzer(
    client: ContentUnderstandingClient,
    analyzer_id: str,
    completion_model: str,
    embedding_model: str,
    poll_seconds: float,
    timeout_seconds: int,
) -> None:
    if is_reserved_prebuilt_id(analyzer_id):
        raise SystemExit(
            "--ensure-layout-figure-analyzer requires a custom analyzer ID, not a prebuilt one. "
            f"Use --analyzer {DEFAULT_LAYOUT_FIGURE_ANALYZER_ID} (or another custom ID)."
        )

    completion_model = normalize_model_name(completion_model)
    embedding_model = normalize_optional_model_name(embedding_model)

    if not completion_model:
        raise SystemExit("Completion model cannot be empty for --ensure-layout-figure-analyzer.")

    # Figure descriptions can require model defaults on some resources.
    ensure_model_defaults(
        client=client,
        completion_model=completion_model,
        embedding_model=embedding_model,
        require_prebuilt_analyzer_embedding=True,
        require_prebuilt_analyzer_completion_mini=True,
    )

    definition = build_layout_figure_analyzer_definition()
    try:
        poller = client.begin_create_analyzer(
            analyzer_id=analyzer_id,
            resource=definition,
            allow_replace=True,
        )
        poll_long_running_operation(
            poller=poller,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            operation_name="analyzer create/update",
        )
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Failed to create/update analyzer.")
        raise SystemExit(message) from error


def ensure_finance_v3_analyzer(
    client: ContentUnderstandingClient,
    analyzer_id: str,
    completion_model: str,
    embedding_model: str,
    poll_seconds: float,
    timeout_seconds: int,
) -> None:
    if is_reserved_prebuilt_id(analyzer_id):
        raise SystemExit(
            "--ensure-finance-v3-analyzer requires a custom analyzer ID, not a prebuilt one. "
            f"Use --analyzer {DEFAULT_FINANCE_V3_ANALYZER_ID} (or another custom ID)."
        )

    completion_model = normalize_model_name(completion_model)
    embedding_model = normalize_optional_model_name(embedding_model)

    if not completion_model:
        raise SystemExit("Completion model cannot be empty for --ensure-finance-v3-analyzer.")

    ensure_model_defaults(
        client=client,
        completion_model=completion_model,
        embedding_model=embedding_model,
        require_prebuilt_analyzer_embedding=True,
        require_prebuilt_analyzer_completion_mini=True,
    )

    definition = build_finance_v3_analyzer_definition(completion_model, embedding_model)
    try:
        poller = client.begin_create_analyzer(
            analyzer_id=analyzer_id,
            resource=definition,
            allow_replace=True,
        )
        poll_long_running_operation(
            poller=poller,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            operation_name="analyzer create/update",
        )
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Failed to create/update analyzer.")
        raise SystemExit(message) from error


def verify_figure_setting(analyzer: dict[str, Any], requested_setting: str) -> None:
    if requested_setting == "keep":
        return

    desired = requested_setting == "on"
    config = analyzer.get("config") or {}
    current = config.get("enableFigureAnalysis")
    if current is None:
        current = config.get("enable_figure_analysis")
    if current is None:
        raise SystemExit(
            "The analyzer definition does not expose config.enableFigureAnalysis. "
            "Use --figures keep or choose an analyzer that declares that setting."
        )
    if bool(current) != desired:
        analyzer_id = analyzer.get("analyzerId") or analyzer.get("analyzer_id") or "<unknown>"
        raise SystemExit(
            "Requested --figures setting does not match the analyzer configuration. "
            f"Analyzer '{analyzer_id}' has enableFigureAnalysis={current}. "
            "Figure analysis is configured on the analyzer itself, so choose an "
            "analyzer with the right setting or create a copied/custom analyzer first."
        )


def submit_analyze(
    client: ContentUnderstandingClient,
    analyzer_id: str,
    file_path: Path,
    processing_location: str,
) -> Any:
    try:
        return client.begin_analyze_binary(
            analyzer_id=analyzer_id,
            binary_input=file_path.read_bytes(),
            content_type=detect_mime_type(file_path),
            processing_location=processing_location,
        )
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Analyze call failed.")
        raise SystemExit(message) from error


def poll_result(
    poller: Any,
    poll_seconds: float,
    timeout_seconds: int,
) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline and not poller.done():
        status = poller.status()
        print(f"Status: {status}")
        time.sleep(poll_seconds)

    if not poller.done():
        raise SystemExit(f"Timed out after {timeout_seconds} seconds waiting for analysis.")

    final_status = poller.status()
    print(f"Status: {final_status}")
    try:
        result = poller.result()
    except HttpResponseError as error:
        message = _message_from_http_error(error, "The analyze operation failed.")
        if str(message).strip().lower() in {"invalid request.", "invalid request"}:
            payload = _get_error_payload(error)
            if payload:
                message = f"{message} Full error: {json.dumps(payload.get('error') or payload)}"
        raise SystemExit(message) from error
    return _to_dict(result)


def poll_long_running_operation(
    poller: Any,
    poll_seconds: float,
    timeout_seconds: int,
    operation_name: str,
) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline and not poller.done():
        status = str(poller.status()).lower()
        print(f"{operation_name} status: {status}")
        time.sleep(poll_seconds)

    if not poller.done():
        raise SystemExit(f"Timed out after {timeout_seconds} seconds waiting for {operation_name}.")

    status = str(poller.status()).lower()
    print(f"{operation_name} status: {status}")
    try:
        result = poller.result()
    except HttpResponseError as error:
        message = _message_from_http_error(error, f"The {operation_name} failed.")
        if str(message).strip().lower() in {"invalid request.", "invalid request"}:
            payload = _get_error_payload(error)
            if payload:
                message = f"{message} Full error: {json.dumps(payload.get('error') or payload)}"
        raise SystemExit(message) from error
    return _to_dict(result)


def write_outputs(file_path: Path, analyzer_id: str, result: dict[str, Any]) -> list[Path]:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stem = file_path.stem.replace(" ", "_")
    safe_analyzer = analyzer_id.replace("/", "_")
    base_name = f"{stem}__{safe_analyzer}__{stamp}"

    json_path = RESULTS_DIR / f"{base_name}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    written = [json_path]
    markdown_blocks = []
    contents = result.get("result", {}).get("contents", [])
    if not contents:
        contents = result.get("contents", [])
    for index, content in enumerate(contents, start=1):
        markdown = content.get("markdown")
        if not markdown:
            continue
        markdown_blocks.append(f"# Content {index}\n\n{markdown}".strip())

    if markdown_blocks:
        markdown_path = RESULTS_DIR / f"{base_name}.md"
        markdown_path.write_text("\n\n".join(markdown_blocks) + "\n", encoding="utf-8")
        written.append(markdown_path)

    return written


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True)


def print_analyzer_summary(analyzer: dict[str, Any]) -> None:
    analyzer_id = (
        analyzer.get("analyzerId")
        or analyzer.get("analyzer_id")
        or analyzer.get("id")
        or analyzer.get("name")
        or "<unknown>"
    )
    description = analyzer.get("description")
    base_analyzer = analyzer.get("baseAnalyzerId") or analyzer.get("base_analyzer_id")
    models = analyzer.get("models") or {}
    config = analyzer.get("config") or {}

    field_schema = analyzer.get("fieldSchema") or analyzer.get("field_schema") or {}
    fields = field_schema.get("fields") if isinstance(field_schema, dict) else None
    field_names = sorted(fields.keys()) if isinstance(fields, dict) else []

    print(f"Analyzer: {analyzer_id}")
    if description:
        print(f"  Description: {description}")
    print(f"  Base analyzer: {base_analyzer or '<none>'}")

    if models:
        print("  Model mappings:")
        for model_kind in sorted(models.keys()):
            print(f"    {model_kind}: {_format_value(models[model_kind])}")
    else:
        print("  Model mappings: <none>")

    if config:
        print("  Config/customizations:")
        for key in sorted(config.keys()):
            print(f"    {key}: {_format_value(config[key])}")
    else:
        print("  Config/customizations: <none>")

    if field_names:
        print(f"  Field schema fields ({len(field_names)}): {', '.join(field_names)}")
    else:
        print("  Field schema fields: <none>")

    print()


def list_analyzers(client: ContentUnderstandingClient, include_prebuilt: bool) -> int:
    if include_prebuilt:
        print("Listing analyzers (including prebuilt)...")
    else:
        print("Listing custom analyzers...")
    try:
        analyzers = [_to_dict(item) for item in client.list_analyzers()]
    except HttpResponseError as error:
        message = _message_from_http_error(error, "Failed to list analyzers.")
        raise SystemExit(message) from error

    if not include_prebuilt:
        filtered: list[dict[str, Any]] = []
        for item in analyzers:
            analyzer_id = str(
                item.get("analyzerId")
                or item.get("analyzer_id")
                or item.get("id")
                or item.get("name")
                or ""
            )
            if analyzer_id.lower().startswith("prebuilt-"):
                continue
            filtered.append(item)
        analyzers = filtered

    if not analyzers:
        if include_prebuilt:
            print("No analyzers were returned by the service.")
        else:
            print("No custom analyzers were returned by the service.")
        return 0

    analyzers.sort(
        key=lambda item: str(
            item.get("analyzerId")
            or item.get("analyzer_id")
            or item.get("id")
            or item.get("name")
            or ""
        ).lower()
    )

    print(f"Found {len(analyzers)} analyzer(s).")
    print()
    for analyzer in analyzers:
        print_analyzer_summary(analyzer)
    return 0

def main() -> int:
    args = parse_args()
    endpoint = require_env("AZURE_CONTENT_UNDERSTANDING_ENDPOINT").rstrip("/")
    credential = DefaultAzureCredential()

    if args.list_analyzers:
        print("Mode: list analyzers")
        print("Auth: Entra (DefaultAzureCredential)")
        with ContentUnderstandingClient(endpoint=endpoint, credential=credential, api_version=API_VERSION) as client:
            return list_analyzers(client, include_prebuilt=args.include_prebuilt)

    if not args.file:
        raise SystemExit("A file is required unless --list-analyzers is specified.")

    input_file = ensure_data_file(args.file)
    analyzer_input = args.analyzer
    if args.ensure_finance_v3_analyzer and analyzer_input == "prebuilt-layout":
        analyzer_input = DEFAULT_FINANCE_V3_ANALYZER_ID
    analyzer_id = normalize_analyzer_id(analyzer_input)

    print(f"Input: {input_file.name}")
    print(f"Analyzer: {analyzer_id}")
    print("Auth: Entra (DefaultAzureCredential)")
    if analyzer_id != analyzer_input:
        print(f"Normalized analyzer ID from '{analyzer_input}' to '{analyzer_id}'")

    with ContentUnderstandingClient(endpoint=endpoint, credential=credential, api_version=API_VERSION) as client:
        selected_bootstrap_count = sum(
            int(flag)
            for flag in (
                args.ensure_finance_analyzer,
                args.ensure_finance_v3_analyzer,
                args.ensure_layout_figure_analyzer,
            )
        )
        if selected_bootstrap_count > 1:
            raise SystemExit(
                "Use only one bootstrap flag at a time: "
                "--ensure-finance-analyzer, --ensure-finance-v3-analyzer, "
                "or --ensure-layout-figure-analyzer."
            )

        if args.ensure_finance_analyzer:
            print(
                "Ensuring custom analyzer "
                f"'{analyzer_id}' with completion='{args.completion_model}' "
                f"and embedding='{args.embedding_model}'"
            )
            ensure_finance_analyzer(
                client=client,
                analyzer_id=analyzer_id,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
            )
        elif args.ensure_finance_v3_analyzer:
            print(
                "Ensuring weekly-market finance analyzer "
                f"'{analyzer_id}' with completion='{args.completion_model}' "
                f"and embedding='{args.embedding_model}'"
            )
            ensure_finance_v3_analyzer(
                client=client,
                analyzer_id=analyzer_id,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
            )
        elif args.ensure_layout_figure_analyzer:
            print(
                "Ensuring layout+figure analyzer "
                f"'{analyzer_id}' with completion='{args.completion_model}' "
                f"and embedding='{args.embedding_model}'"
            )
            ensure_layout_figure_analyzer(
                client=client,
                analyzer_id=analyzer_id,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
            )

        if analyzer_id == "prebuilt-documentSearch":
            ensure_model_defaults(
                client=client,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                require_prebuilt_analyzer_embedding=True,
                require_prebuilt_analyzer_completion_mini=True,
            )

        analyzer = get_analyzer(client, analyzer_id)
        verify_figure_setting(analyzer, args.figures)

        poller = submit_analyze(
            client=client,
            analyzer_id=analyzer_id,
            file_path=input_file,
            processing_location=args.processing_location,
        )
        print("Analyze request accepted.")

        result = poll_result(
            poller=poller,
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
        )

    outputs = write_outputs(input_file, analyzer_id, result)
    print("Wrote:")
    for output in outputs:
        print(f"  {output}")

    contents = result.get("result", {}).get("contents", [])
    if not contents:
        contents = result.get("contents", [])
    figure_count = sum(len(item.get("figures", [])) for item in contents)
    field_names = sorted(
        {
            key
            for item in contents
            for key in item.get("fields", {}).keys()
        }
    )
    print(f"Content items: {len(contents)}")
    print(f"Figures returned: {figure_count}")
    if field_names:
        print(f"Fields: {', '.join(field_names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())