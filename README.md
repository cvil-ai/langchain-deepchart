# `langchain-deepchart`

Official **LangChain** & **LangGraph** integration for **DeepChart by CVIL** (`cvil.ai`) — extract calibrated numeric `(x, y)` series, CSV, and Markdown tables from chart images (`PNG`, `JPEG`, `WebP`) and multi-panel PDF reports at **$0.003 per chart** (`$0` on failed or chartless pages).

- **Keyless by default:** works immediately out of the box with **20 charts/day per IP** — no API key required to try
- **Free developer tier:** **100 charts/month** (valid email required, no credit card) via `POST https://api.cvil.ai/v1/auth/register` ([`auth.md`](https://cvil.ai/auth.md))
- **Verified accuracy:** `96.40%` ChartInfo mean (`99.28%` median) on 190 scientific charts · **#2 overall on ParseBench 2 pure-line charts** (`88.23` global, `92.09` single-line)
- **Full sync + native async:** `lazy_load()` / `alazy_load()` and `_run()` / `_arun()` built on `deepchart>=0.2.1`

## Install

```bash
pip install langchain-deepchart
```

## 1. Document Loader (`DeepChartLoader`)

Load chart images or PDF reports straight into LangChain `Document` objects ready for RAG, vector stores, and indexing:

```python
from langchain_deepchart import DeepChartLoader

# Single chart image (local path, URL, or bytes) — works keyless!
docs = DeepChartLoader("figure1.png").load()
print(docs[0].page_content)      # Markdown table (or CSV/JSON via output_format="csv")
print(docs[0].metadata["axes"])  # Calibrated axis ranges, units, and scale metadata

# Multi-chart PDF report — emits one Document per detected chart panel
pdf_docs = DeepChartLoader(
    "annual_report.pdf",
    pages="1-5",
    split_pdf_charts=True,
    include_audit=True,
).load()

for doc in pdf_docs:
    print(f"Page {doc.metadata['page']} — {doc.metadata['title']}")
    print(doc.page_content)
```

### Async Loading

```python
docs = await DeepChartLoader(["fig1.png", "report.pdf"], pages="1-3").aload()
```

## 2. Agent Tools for LangChain & LangGraph

Give any LangChain / LangGraph agent calibrated chart extraction tools instead of asking an LLM to eyeball curves:

```python
from langchain_deepchart import DeepChartExtractTool, DeepChartPdfTool, DeepChartToolkit

# Individual tools (keyless by default, or pass api_key="dc_live_..." / DEEPCHART_API_KEY)
chart_tool = DeepChartExtractTool()
pdf_tool = DeepChartPdfTool()

# Or grab the full toolkit with structured JSON artifacts attached
toolkit = DeepChartToolkit(response_format="content_and_artifact")
tools = toolkit.get_tools()

# Bind directly to any chat model or LangGraph ReAct agent:
# agent = create_react_agent(model, tools)
```

## Pricing & Guarantees

| Tier | Quota / Price | Credit Card |
|---|---|---|
| **Keyless** | 20 charts / day per IP | No |
| **Free Developer** | 100 charts / month | No |
| **Pay-As-You-Go** | **$0.003 / extracted chart** (`$3.00 / 1,000`) | Only above free tier |

Failed extractions, non-chart images, and text-only PDF pages always return `billed_images = 0` and are never billed.

Links: [cvil.ai/deepchart](https://cvil.ai/deepchart) · [auth.md](https://cvil.ai/auth.md) · [llms.txt](https://cvil.ai/llms.txt) · [pricing.json](https://cvil.ai/pricing.json)
