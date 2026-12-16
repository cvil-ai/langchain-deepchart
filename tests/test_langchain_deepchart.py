"""Unit tests for langchain-deepchart (sync + async, images + PDFs, tools + loader)."""
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from deepchart import AsyncDeepChart, DeepChart
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage

from langchain_deepchart import (
    DeepChartExtractTool,
    DeepChartLoader,
    DeepChartPdfTool,
    DeepChartQuotaTool,
    DeepChartToolkit,
)

SAMPLE_IMAGE_RESP: dict[str, Any] = {
    "id": "dc_img_001",
    "status": "ok",
    "chart_type": "2d_line_plot",
    "title": "Quarterly Revenue",
    "axes": {
        "x": {"label": "Quarter", "scale": "linear", "unit": None, "calibrated": True, "range": [1.0, 4.0]},
        "y": {"label": "USD Millions", "scale": "linear", "unit": "USD M", "calibrated": True, "range": [0.0, 50.0]},
    },
    "series": [
        {
            "name": "ARR",
            "source": "native_stroke",
            "color": "#0f4c81",
            "line_style": "solid",
            "point_count": 2,
            "points": [{"x": 1.0, "y": 12.5}, {"x": 2.0, "y": 18.0}],
        }
    ],
    "table": {"columns": ["x", "ARR"], "rows": [[1.0, 12.5], [2.0, 18.0]]},
    "csv": "x,ARR\n1.0,12.5\n2.0,18.0\n",
    "markdown": "| x | ARR |\n| --- | --- |\n| 1.0 | 12.5 |\n| 2.0 | 18.0 |",
    "audit": {
        "ours_ok": True,
        "gemini_ok": True,
        "native_stroke_ratio": 1.0,
        "series_sources": {"ARR": "native_stroke"},
        "warnings": [],
    },
    "meta": {
        "model_version": "deepchart-2026-12-09",
        "engine_commit": "7978a05",
        "latency_ms": 2100,
        "billed_images": 0,
        "unit_price_usd": 0.003,
        "auth_mode": "keyless",
        "tier": "keyless",
        "remaining_quota": 19,
        "cached": False,
        "image_sha256": "abc123",
        "image_width": 800,
        "image_height": 500,
    },
}

SAMPLE_PDF_RESP: dict[str, Any] = {
    "id": "dc_pdf_001",
    "status": "ok",
    "charts": [
        {
            "page": 1,
            "chart_index": 0,
            "status": "ok",
            "chart_type": "2d_line_plot",
            "figure_title": "News Sources by Country",
            "panel_title": "Germany",
            "box_2d": [100.0, 50.0, 480.0, 950.0],
            "y_unit": "%",
            "x_cadence": "yearly",
            "axes": {
                "x": {"label": "Year", "scale": "linear", "calibrated": True, "range": [2020.0, 2022.0]},
                "y": {"label": "Share", "scale": "linear", "unit": "%", "calibrated": True, "range": [0.0, 100.0]},
            },
            "series": [
                {
                    "name": "Online",
                    "source": "native_stroke",
                    "point_count": 2,
                    "points": [{"x": 2020.0, "y": 68.0}, {"x": 2022.0, "y": 71.0}],
                }
            ],
            "table": {"columns": ["x", "Online"], "rows": [[2020.0, 68.0], [2022.0, 71.0]]},
            "csv": "x,Online\n2020.0,68.0\n2022.0,71.0\n",
            "markdown": "| x | Online |\n| --- | --- |\n| 2020.0 | 68.0 |\n| 2022.0 | 71.0 |",
            "html_table": "<table><tr><th>x</th><th>Online</th></tr></table>",
            "audit": {
                "ours_ok": True,
                "gemini_ok": True,
                "native_stroke_ratio": 0.98,
                "series_sources": {"Online": "native_stroke"},
                "warnings": [],
            },
        },
        {
            "page": 2,
            "chart_index": 0,
            "status": "ok",
            "chart_type": "2d_line_plot",
            "figure_title": "News Sources by Country",
            "panel_title": "Argentina",
            "y_unit": "%",
            "axes": {
                "x": {"label": "Year", "scale": "linear", "calibrated": True, "range": [2020.0, 2022.0]},
                "y": {"label": "Share", "scale": "linear", "unit": "%", "calibrated": True, "range": [0.0, 100.0]},
            },
            "series": [
                {
                    "name": "Online",
                    "source": "native_stroke",
                    "point_count": 2,
                    "points": [{"x": 2020.0, "y": 82.0}, {"x": 2022.0, "y": 85.0}],
                }
            ],
            "table": {"columns": ["x", "Online"], "rows": [[2020.0, 82.0], [2022.0, 85.0]]},
            "csv": "x,Online\n2020.0,82.0\n2022.0,85.0\n",
            "markdown": "| x | Online |\n| --- | --- |\n| 2020.0 | 82.0 |\n| 2022.0 | 85.0 |",
        },
    ],
    "markdown": "## Page 1 — Germany\n| x | Online |\n\n## Page 2 — Argentina\n| x | Online |",
    "meta": {
        "model_version": "deepchart-2026-12-09",
        "engine_commit": "7978a05",
        "router_model": "gemini-2.5-flash",
        "router_thinking_budget": 0,
        "latency_ms": 4200,
        "total_pages": 2,
        "pages_processed": [1, 2],
        "charts_detected": 2,
        "charts_extracted": 2,
        "billed_images": 0,
        "unit_price_usd": 0.003,
        "auth_mode": "keyless",
        "tier": "keyless",
        "remaining_quota": 17,
        "cached": False,
        "pdf_sha256": "pdfsha",
    },
}

SAMPLE_USAGE_RESP: dict[str, Any] = {
    "auth_mode": "keyless",
    "tier": "keyless",
    "used": 3,
    "limit": 20,
    "remaining": 17,
    "period": "day",
    "unit_price_usd": 0.003,
    "zero_charge_on_failure": True,
    "upgrade_url": "https://cvil.ai/pricing",
    "auth_md_url": "https://cvil.ai/auth.md",
}


def _make_mock_handler(recorded: list[tuple[str, str]], *, rate_limit: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.method, request.url.path))
        if rate_limit and request.url.path.startswith("/v1/extract"):
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "keyless_daily_limit",
                        "message": "Daily keyless limit reached (20/day).",
                        "auth_md_url": "https://cvil.ai/auth.md",
                    }
                },
            )
        if request.url.path == "/v1/extract":
            return httpx.Response(200, json=SAMPLE_IMAGE_RESP)
        if request.url.path == "/v1/extract/pdf":
            return httpx.Response(200, json=SAMPLE_PDF_RESP)
        if request.url.path == "/v1/usage":
            return httpx.Response(200, json=SAMPLE_USAGE_RESP)
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "not found"}})

    return handler


def test_loader_image_and_pdf_split_sync() -> None:
    recorded: list[tuple[str, str]] = []
    client = DeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded)))

    loader = DeepChartLoader(
        ["https://example.com/chart.png", "https://example.com/report.pdf"],
        pages="1-2",
        include_html=True,
        client=client,
    )
    docs = loader.load()

    assert len(docs) == 3
    assert all(isinstance(d, Document) for d in docs)
    assert recorded == [("POST", "/v1/extract"), ("POST", "/v1/extract/pdf")]

    img_doc = docs[0]
    assert "| x | ARR |" in img_doc.page_content
    assert img_doc.metadata["source_type"] == "image"
    assert img_doc.metadata["title"] == "Quarterly Revenue"
    assert img_doc.metadata["native_stroke_ratio"] == 1.0
    assert img_doc.metadata["axes_calibrated"] is True

    pdf_doc_1, pdf_doc_2 = docs[1], docs[2]
    assert pdf_doc_1.metadata["source_type"] == "pdf"
    assert pdf_doc_1.metadata["page"] == 1
    assert pdf_doc_1.metadata["title"] == "Germany"
    assert pdf_doc_1.metadata["html_table"].startswith("<table>")
    assert pdf_doc_2.metadata["page"] == 2
    assert pdf_doc_2.metadata["title"] == "Argentina"


def test_loader_pdf_combined_csv_bytes() -> None:
    recorded: list[tuple[str, str]] = []
    client = DeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded)))

    loader = DeepChartLoader(
        b"%PDF-1.4\n%%EOF\n",
        output_format="csv",
        split_pdf_charts=False,
        client=client,
    )
    docs = loader.load()
    assert len(docs) == 1
    assert recorded == [("POST", "/v1/extract/pdf")]
    assert "# Page 1 Chart 1 (News Sources by Country)" in docs[0].page_content
    assert "2020.0,68.0" in docs[0].page_content
    assert docs[0].metadata["charts_extracted"] == 2


@pytest.mark.asyncio
async def test_loader_aload_async() -> None:
    recorded: list[tuple[str, str]] = []
    async_client = AsyncDeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded)))
    loader = DeepChartLoader(
        ["https://example.com/chart.png", "https://example.com/report.pdf"],
        async_client=async_client,
    )
    docs = await loader.aload()
    await async_client.aclose()

    assert len(docs) == 3
    assert recorded == [("POST", "/v1/extract"), ("POST", "/v1/extract/pdf")]


def test_tools_and_toolkit_with_artifacts() -> None:
    recorded: list[tuple[str, str]] = []
    client = DeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded)))
    toolkit = DeepChartToolkit(
        api_key="dc_live_secret_123",
        response_format="content_and_artifact",
        client=client,
    )
    tools = toolkit.get_tools()
    assert [t.name for t in tools] == [
        "deepchart_extract_chart",
        "deepchart_extract_pdf_charts",
        "deepchart_get_quota",
    ]
    # API key must never appear in repr
    assert "dc_live_secret_123" not in repr(tools[0])

    img_msg = tools[0].invoke(
        {
            "name": "deepchart_extract_chart",
            "args": {"source": "https://example.com/chart.png", "output_format": "csv"},
            "id": "call_1",
            "type": "tool_call",
        }
    )
    assert isinstance(img_msg, ToolMessage)
    assert "x,ARR" in img_msg.content
    assert img_msg.artifact["id"] == "dc_img_001"

    pdf_msg = tools[1].invoke(
        {
            "name": "deepchart_extract_pdf_charts",
            "args": {"source": "https://example.com/report.pdf", "pages": "1-2"},
            "id": "call_2",
            "type": "tool_call",
        }
    )
    assert isinstance(pdf_msg, ToolMessage)
    assert "Germany" in pdf_msg.content
    assert pdf_msg.artifact["meta"]["charts_extracted"] == 2

    quota_msg = tools[2].invoke(
        {
            "name": "deepchart_get_quota",
            "args": {},
            "id": "call_3",
            "type": "tool_call",
        }
    )
    assert isinstance(quota_msg, ToolMessage)
    assert json.loads(quota_msg.content)["remaining"] == 17


@pytest.mark.asyncio
async def test_tools_async_and_rate_limit_message() -> None:
    recorded: list[tuple[str, str]] = []
    ok_async = AsyncDeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded)))
    tool = DeepChartExtractTool(async_client=ok_async)
    out = await tool.ainvoke({"source": "https://example.com/chart.png"})
    await ok_async.aclose()
    assert "Quarterly Revenue" in out
    assert "| x | ARR |" in out

    rl_async = AsyncDeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded, rate_limit=True)))
    pdf_tool = DeepChartPdfTool(async_client=rl_async)
    rl_out = await pdf_tool.ainvoke({"source": "https://example.com/report.pdf"})
    await rl_async.aclose()
    assert "https://cvil.ai/auth.md" in rl_out
    assert "keyless_daily_limit" in rl_out

    quota_tool = DeepChartQuotaTool(client=DeepChart(transport=httpx.MockTransport(_make_mock_handler(recorded))))
    quota_out = quota_tool.invoke({})
    assert '"tier": "keyless"' in quota_out
