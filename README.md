# Azure Content Understanding Demo

This repo contains one small Python script: `demo.py`.

It does four things:

1. Reads one local file from `./data`
2. Sends it to Azure Content Understanding
3. Polls until the analysis finishes
4. Writes the raw JSON result and extracted markdown into `./results`

## Why this sample is simple

- It uses the REST API directly instead of a higher-level SDK.
- It keeps everything in one file so the request/response flow is easy to inspect.
- It does not hide analyzer behavior behind extra abstractions.

## Prerequisites

You need an Azure Content Understanding resource in Azure AI Foundry and an endpoint URL.

This sample authenticates with Microsoft Entra (via `DefaultAzureCredential`).

Depending on the analyzer you use, you might also need model deployments already configured in the resource.

Examples:

- `prebuilt-layout` does layout extraction and does not need an LLM deployment.
- `prebuilt-documentSearch` uses richer semantic extraction and figure descriptions.
- A custom analyzer can extract your own fields if you pass its analyzer ID.

## Setup

Create and activate a virtual environment, then install the single dependency:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set the environment variables shown in `.env.example`.

The script also reads `.env` automatically from the project root. If you set:

- `AZURE_CONTENT_UNDERSTANDING_COMPLETION_MODEL`
- `AZURE_CONTENT_UNDERSTANDING_EMBEDDING_MODEL`

you can omit `--completion-model` and `--embedding-model` on the command line.

PowerShell example:

```powershell
$env:AZURE_CONTENT_UNDERSTANDING_ENDPOINT="https://your-resource.services.ai.azure.com"
```

Authenticate to Azure (one common local option):

```powershell
az login
```

The identity you use must have permission to call the Content Understanding resource (for example, Cognitive Services User).

## Usage

Run against a file in `./data`:

```powershell
python demo.py "JPM Q1 2024.pdf"
```

Use a different analyzer:

```powershell
python demo.py "JPM Q1 2024.pdf" --analyzer prebuilt-documentSearch
```

Use a custom analyzer:

```powershell
python demo.py "JPM Q1 2024.pdf" --analyzer my-custom-analyzer
```

Create or update a semantic finance analyzer and run it in one command:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer finance_semantic_v1 --ensure-finance-analyzer
```

Create or update a layout-focused analyzer with figure analysis and
figure description enabled, then run it:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer layout_figures_v1 --ensure-layout-figure-analyzer
```

After it is created once, run it like any other analyzer:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer layout_figures_v1 --figures on
```

Use explicit model names for the custom analyzer bootstrap:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer finance_semantic_v1 --ensure-finance-analyzer --completion-model gpt-5.2 --embedding-model text-embedding-3-small
```

If those values are in `.env`, the shorter command works:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer finance_semantic_v1 --ensure-finance-analyzer
```

The built-in finance schema includes a mix of:

- extract fields (for values like totals and dates)
- classify field (document type)
- generate fields (semantic summary and risk flags)

That makes it useful for validating LLM-backed semantic behavior, not just layout extraction.

Check that the chosen analyzer already has figure analysis enabled:

```powershell
python demo.py "2pageTableChart.pdf" --analyzer prebuilt-documentSearch --figures on
```

Check that the chosen analyzer already has figure analysis disabled:

```powershell
python demo.py "JPM Q1 2024.pdf" --analyzer my-text-only-analyzer --figures off
```

## Important note about figure analysis

`figureAnalysis` is not a per-request switch on the analyze call.

It is part of the analyzer configuration. This script checks the analyzer definition before running:

- `--figures keep` means do not enforce anything
- `--figures on` means fail unless the analyzer has `config.enableFigureAnalysis=true`
- `--figures off` means fail unless the analyzer has `config.enableFigureAnalysis=false`

That keeps the script honest and avoids mutating analyzers behind the scenes.

If you want both figure-aware and text-only behavior, keep two analyzer IDs and choose the one you want per run.

## Output

The script creates `./results` automatically.

For each run it writes:

- one `.json` file with the full service response
- one `.md` file if the service returned markdown content

## Supported input style

The script only accepts files under `./data`. This keeps the demo narrow and predictable.