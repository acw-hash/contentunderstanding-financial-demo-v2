from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from azure.identity import DefaultAzureCredential


API_VERSION = "2025-11-01"
COGNITIVE_SCOPE = "https://cognitiveservices.azure.com/.default"
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_FINANCE_ANALYZER_ID = "finance_semantic_v1"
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
        help="File name or path under ./data, for example 'JPM Q1 2024.pdf'.",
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


def build_headers(access_token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }


def get_access_token(credential: DefaultAzureCredential) -> str:
    return credential.get_token(COGNITIVE_SCOPE).token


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


def get_json(session: requests.Session, url: str, headers: dict[str, str]) -> dict[str, Any]:
    response = session.get(url, headers=headers, timeout=60)
    raise_for_status(response)
    return response.json()


def get_analyzer(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
    analyzer_id: str,
) -> dict[str, Any]:
    url = f"{endpoint}/contentunderstanding/analyzers/{analyzer_id}?api-version={API_VERSION}"
    return get_json(session, url, build_headers(get_access_token(credential)))


def get_defaults(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
) -> dict[str, Any]:
    url = f"{endpoint}/contentunderstanding/defaults?api-version={API_VERSION}"
    return get_json(session, url, build_headers(get_access_token(credential)))


def ensure_model_defaults(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
    completion_model: str,
    embedding_model: str | None,
    require_prebuilt_analyzer_embedding: bool = False,
    require_prebuilt_analyzer_completion_mini: bool = False,
) -> None:
    request_url = f"{endpoint}/contentunderstanding/defaults?api-version={API_VERSION}"
    get_response = session.get(
        request_url,
        headers=build_headers(get_access_token(credential)),
        timeout=60,
    )

    current: dict[str, str] = {}
    if get_response.ok:
        defaults = get_response.json()
        current = defaults.get("modelDeployments") or {}
    else:
        try:
            payload = get_response.json()
            inner_error = payload.get("error", {}).get("innererror", {})
            if inner_error.get("code") != "DefaultsNotSet":
                raise_for_status(get_response)
        except ValueError:
            raise_for_status(get_response)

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

    headers = build_headers(get_access_token(credential))
    headers["Content-Type"] = "application/merge-patch+json"

    response = session.patch(
        request_url,
        headers=headers,
        json={"modelDeployments": to_update},
        timeout=120,
    )
    raise_for_status(response)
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


def ensure_finance_analyzer(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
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
        session=session,
        endpoint=endpoint,
        credential=credential,
        completion_model=completion_model,
        embedding_model=embedding_model,
        require_prebuilt_analyzer_embedding=True,
        require_prebuilt_analyzer_completion_mini=True,
    )

    request_url = f"{endpoint}/contentunderstanding/analyzers/{analyzer_id}?api-version={API_VERSION}"
    definition = build_finance_analyzer_definition(completion_model, embedding_model)

    response = session.put(
        request_url,
        headers=build_headers(get_access_token(credential)),
        json=definition,
        timeout=120,
    )
    raise_for_status(response)

    operation_location = response.headers.get("Operation-Location")
    if operation_location:
        poll_long_running_operation(
            session=session,
            credential=credential,
            operation_location=operation_location,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            operation_name="analyzer create/update",
        )


def ensure_layout_figure_analyzer(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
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
        session=session,
        endpoint=endpoint,
        credential=credential,
        completion_model=completion_model,
        embedding_model=embedding_model,
        require_prebuilt_analyzer_embedding=True,
        require_prebuilt_analyzer_completion_mini=True,
    )

    request_url = f"{endpoint}/contentunderstanding/analyzers/{analyzer_id}?api-version={API_VERSION}"
    definition = build_layout_figure_analyzer_definition()

    response = session.put(
        request_url,
        headers=build_headers(get_access_token(credential)),
        json=definition,
        timeout=120,
    )
    raise_for_status(response)

    operation_location = response.headers.get("Operation-Location")
    if operation_location:
        poll_long_running_operation(
            session=session,
            credential=credential,
            operation_location=operation_location,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            operation_name="analyzer create/update",
        )


def verify_figure_setting(analyzer: dict[str, Any], requested_setting: str) -> None:
    if requested_setting == "keep":
        return

    desired = requested_setting == "on"
    current = analyzer.get("config", {}).get("enableFigureAnalysis")
    if current is None:
        raise SystemExit(
            "The analyzer definition does not expose config.enableFigureAnalysis. "
            "Use --figures keep or choose an analyzer that declares that setting."
        )
    if bool(current) != desired:
        analyzer_id = analyzer.get("analyzerId", "<unknown>")
        raise SystemExit(
            "Requested --figures setting does not match the analyzer configuration. "
            f"Analyzer '{analyzer_id}' has enableFigureAnalysis={current}. "
            "Figure analysis is configured on the analyzer itself, so choose an "
            "analyzer with the right setting or create a copied/custom analyzer first."
        )


def submit_analyze(
    session: requests.Session,
    endpoint: str,
    credential: DefaultAzureCredential,
    analyzer_id: str,
    file_path: Path,
    processing_location: str,
) -> str:
    request_url = (
        f"{endpoint}/contentunderstanding/analyzers/{analyzer_id}:analyze"
        f"?api-version={API_VERSION}&processingLocation={processing_location}"
    )
    payload = {
        "inputs": [
            {
                "name": file_path.name,
                "mimeType": detect_mime_type(file_path),
                "data": base64.b64encode(file_path.read_bytes()).decode("ascii"),
            }
        ]
    }
    response = session.post(
        request_url,
        headers=build_headers(get_access_token(credential)),
        json=payload,
        timeout=120,
    )
    raise_for_status(response)

    operation_location = response.headers.get("Operation-Location")
    if not operation_location:
        raise SystemExit("Analyze call succeeded but did not return Operation-Location.")
    return operation_location


def poll_result(
    session: requests.Session,
    credential: DefaultAzureCredential,
    operation_location: str,
    poll_seconds: float,
    timeout_seconds: int,
) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        result = get_json(
            session,
            operation_location,
            build_headers(get_access_token(credential)),
        )
        status = result.get("status")
        print(f"Status: {status}")
        if status == "Succeeded":
            return result
        if status in {"Failed", "Canceled"}:
            error = result.get("error") or {}
            message = error.get("message", "The analyze operation failed.")
            if str(message).strip().lower() in {"invalid request.", "invalid request"}:
                message = f"{message} Full error: {json.dumps(error)}"
            raise SystemExit(message)
        time.sleep(poll_seconds)

    raise SystemExit(f"Timed out after {timeout_seconds} seconds waiting for analysis.")


def poll_long_running_operation(
    session: requests.Session,
    credential: DefaultAzureCredential,
    operation_location: str,
    poll_seconds: float,
    timeout_seconds: int,
    operation_name: str,
) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        result = get_json(
            session,
            operation_location,
            build_headers(get_access_token(credential)),
        )
        status = str(result.get("status", "")).lower()
        print(f"{operation_name} status: {status}")
        if status == "succeeded":
            return result
        if status in {"failed", "canceled"}:
            error = result.get("error") or {}
            message = error.get("message", f"The {operation_name} failed.")
            if str(message).strip().lower() in {"invalid request.", "invalid request"}:
                message = f"{message} Full error: {json.dumps(error)}"
            raise SystemExit(message)
        time.sleep(poll_seconds)

    raise SystemExit(f"Timed out after {timeout_seconds} seconds waiting for {operation_name}.")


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


def raise_for_status(response: requests.Response) -> None:
    if response.ok:
        return
    try:
        payload = response.json()
        error = payload.get("error", {})
        message = error.get("message") or json.dumps(payload)
        if str(message).strip().lower() in {"invalid request.", "invalid request"}:
            message = json.dumps(payload)
    except ValueError:
        message = response.text.strip() or f"HTTP {response.status_code}"
    raise SystemExit(f"Request failed ({response.status_code}): {message}")


def main() -> int:
    args = parse_args()
    endpoint = require_env("AZURE_CONTENT_UNDERSTANDING_ENDPOINT").rstrip("/")
    input_file = ensure_data_file(args.file)
    credential = DefaultAzureCredential()
    analyzer_id = normalize_analyzer_id(args.analyzer)

    print(f"Input: {input_file.name}")
    print(f"Analyzer: {analyzer_id}")
    print("Auth: Entra (DefaultAzureCredential)")
    if analyzer_id != args.analyzer:
        print(f"Normalized analyzer ID from '{args.analyzer}' to '{analyzer_id}'")

    with requests.Session() as session:
        if args.ensure_finance_analyzer and args.ensure_layout_figure_analyzer:
            raise SystemExit(
                "Use only one bootstrap flag at a time: "
                "--ensure-finance-analyzer or --ensure-layout-figure-analyzer."
            )

        if args.ensure_finance_analyzer:
            print(
                "Ensuring custom analyzer "
                f"'{analyzer_id}' with completion='{args.completion_model}' "
                f"and embedding='{args.embedding_model}'"
            )
            ensure_finance_analyzer(
                session=session,
                endpoint=endpoint,
                credential=credential,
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
                session=session,
                endpoint=endpoint,
                credential=credential,
                analyzer_id=analyzer_id,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
            )

        if analyzer_id == "prebuilt-documentSearch":
            ensure_model_defaults(
                session=session,
                endpoint=endpoint,
                credential=credential,
                completion_model=args.completion_model,
                embedding_model=args.embedding_model,
                require_prebuilt_analyzer_embedding=True,
                require_prebuilt_analyzer_completion_mini=True,
            )

        analyzer = get_analyzer(session, endpoint, credential, analyzer_id)
        verify_figure_setting(analyzer, args.figures)

        operation_location = submit_analyze(
            session=session,
            endpoint=endpoint,
            credential=credential,
            analyzer_id=analyzer_id,
            file_path=input_file,
            processing_location=args.processing_location,
        )
        print("Analyze request accepted.")

        result = poll_result(
            session=session,
            credential=credential,
            operation_location=operation_location,
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
        )

    outputs = write_outputs(input_file, analyzer_id, result)
    print("Wrote:")
    for output in outputs:
        print(f"  {output}")

    contents = result.get("result", {}).get("contents", [])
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