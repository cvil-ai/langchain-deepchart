"""LangChain DocumentLoader for DeepChart by CVIL (chart images & PDFs)."""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from deepchart import AsyncDeepChart, DeepChart
from deepchart.models import ExtractPdfResult, ExtractResult, PdfChartItem
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

ChartSource = str | Path | bytes | bytearray
OutputFormat = Literal["markdown", "csv", "json"]
SourceMode = Literal["auto", "image", "pdf"]


def _is_pdf_source(source: ChartSource, mode: SourceMode) -> bool:
    if mode == "pdf":
        return True
    if mode == "image":
        return False
    if isinstance(source, (bytes, bytearray)):
        return bytes(source[:5]) == b"%PDF-"
    if isinstance(source, Path):
        return source.suffix.lower() == ".pdf"
    if isinstance(source, str):
        raw = source.strip()
        if raw.lower().startswith(("http://", "https://")):
            return urlparse(raw).path.lower().endswith(".pdf")
        return Path(raw).suffix.lower() == ".pdf"
    return False


def _source_label(source: ChartSource, index: int) -> str:
    if isinstance(source, (bytes, bytearray)):
        return f"bytes[{index}]"
    return str(source)


def _axes_metadata(axes: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, axis in axes.items():
        out[k] = axis.model_dump() if hasattr(axis, "model_dump") else dict(axis)
    return out


def _axes_calibrated(axes: dict[str, Any]) -> bool:
    if not axes:
        return False
    return all(bool(getattr(ax, "calibrated", False)) for ax in axes.values())


def _format_image_content(result: ExtractResult, output_format: OutputFormat) -> str:
    if output_format == "csv":
        return result.csv or ""
    if output_format == "json":
        return result.model_dump_json(indent=2)
    if result.markdown:
        return result.markdown
    if result.csv:
        return result.csv
    return json.dumps(result.to_records(), indent=2)


def _format_pdf_chart_content(chart: PdfChartItem, output_format: OutputFormat) -> str:
    if output_format == "csv":
        return chart.csv or ""
    if output_format == "json":
        return chart.model_dump_json(indent=2)
    if chart.markdown:
        return chart.markdown
    if chart.csv:
        return chart.csv
    return json.dumps(chart.to_records(), indent=2)


def _format_pdf_combined_content(result: ExtractPdfResult, output_format: OutputFormat) -> str:
    if output_format == "json":
        return result.model_dump_json(indent=2)
    if output_format == "csv":
        parts = []
        for ch in result.charts:
            if ch.status == "ok" and ch.csv:
                header = f"# Page {ch.page} Chart {ch.chart_index + 1}"
                if ch.figure_title:
                    header += f" ({ch.figure_title})"
                parts.append(f"{header}\n{ch.csv.strip()}")
        return "\n\n".join(parts)
    if result.markdown:
        return result.markdown
    return "\n\n".join(
        _format_pdf_chart_content(ch, "markdown") for ch in result.charts if ch.status == "ok"
    )


def _image_result_to_docs(
    result: ExtractResult,
    *,
    source_label: str,
    output_format: OutputFormat,
    skip_empty: bool,
) -> list[Document]:
    if skip_empty and result.status != "ok":
        return []
    metadata: dict[str, Any] = {
        "source": source_label,
        "source_type": "image",
        "extraction_id": result.id,
        "status": result.status,
        "chart_type": result.chart_type,
        "title": result.title,
        "series_names": [s.name for s in result.series],
        "series_count": len(result.series),
        "columns": list(result.table.columns) if result.table else [],
        "row_count": len(result.table.rows) if result.table else 0,
        "axes": _axes_metadata(result.axes),
        "axes_calibrated": _axes_calibrated(result.axes),
        "csv": result.csv,
        "billed_images": result.meta.billed_images,
        "latency_ms": result.meta.latency_ms,
        "model_version": result.meta.model_version,
        "engine_commit": result.meta.engine_commit,
    }
    if result.audit is not None:
        metadata["native_stroke_ratio"] = result.audit.native_stroke_ratio
        metadata["audit_warnings"] = list(result.audit.warnings)
    return [Document(page_content=_format_image_content(result, output_format), metadata=metadata)]


def _pdf_result_to_docs(
    result: ExtractPdfResult,
    *,
    source_label: str,
    output_format: OutputFormat,
    split_pdf_charts: bool,
    skip_empty: bool,
) -> list[Document]:
    if skip_empty and result.status != "ok":
        return []
    if not split_pdf_charts:
        metadata: dict[str, Any] = {
            "source": source_label,
            "source_type": "pdf",
            "extraction_id": result.id,
            "status": result.status,
            "total_pages": result.meta.total_pages,
            "pages_processed": list(result.meta.pages_processed),
            "charts_detected": result.meta.charts_detected,
            "charts_extracted": result.meta.charts_extracted,
            "billed_images": result.meta.billed_images,
            "latency_ms": result.meta.latency_ms,
            "model_version": result.meta.model_version,
            "engine_commit": result.meta.engine_commit,
        }
        return [
            Document(
                page_content=_format_pdf_combined_content(result, output_format),
                metadata=metadata,
            )
        ]

    docs: list[Document] = []
    for ch in result.charts:
        if skip_empty and ch.status != "ok":
            continue
        title = ch.panel_title or ch.figure_title
        metadata = {
            "source": source_label,
            "source_type": "pdf",
            "extraction_id": result.id,
            "page": ch.page,
            "chart_index": ch.chart_index,
            "status": ch.status,
            "chart_type": ch.chart_type,
            "title": title,
            "figure_title": ch.figure_title,
            "panel_title": ch.panel_title,
            "y_unit": ch.y_unit,
            "x_cadence": ch.x_cadence,
            "box_2d": list(ch.box_2d) if ch.box_2d is not None else None,
            "series_names": [s.name for s in ch.series],
            "series_count": len(ch.series),
            "columns": list(ch.table.columns) if ch.table else [],
            "row_count": len(ch.table.rows) if ch.table else 0,
            "axes": _axes_metadata(ch.axes),
            "axes_calibrated": _axes_calibrated(ch.axes),
            "csv": ch.csv,
            "total_pages": result.meta.total_pages,
            "charts_extracted": result.meta.charts_extracted,
            "billed_images": result.meta.billed_images,
            "model_version": result.meta.model_version,
            "engine_commit": result.meta.engine_commit,
        }
        if ch.html_table is not None:
            metadata["html_table"] = ch.html_table
        if ch.audit is not None:
            metadata["native_stroke_ratio"] = ch.audit.native_stroke_ratio
            metadata["audit_warnings"] = list(ch.audit.warnings)
        docs.append(
            Document(
                page_content=_format_pdf_chart_content(ch, output_format),
                metadata=metadata,
            )
        )
    return docs


class DeepChartLoader(BaseLoader):
    """Load calibrated numeric chart tables from images or PDFs into LangChain `Document`s.

    Works keyless out of the box (20 charts/day per IP) or with `DEEPCHART_API_KEY`
    (1,000 free charts/month at `https://cvil.ai/auth.md`, then `$0.003/chart`).
    """

    def __init__(
        self,
        source: ChartSource | Sequence[ChartSource],
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        mode: SourceMode = "auto",
        pages: str | None = None,
        output_format: OutputFormat = "markdown",
        split_pdf_charts: bool = True,
        include_audit: bool = True,
        include_html: bool = False,
        skip_empty: bool = True,
        timeout: float = 120.0,
        client: DeepChart | None = None,
        async_client: AsyncDeepChart | None = None,
    ) -> None:
        if isinstance(source, (str, Path, bytes, bytearray)):
            self.sources: list[ChartSource] = [source]
        else:
            self.sources = list(source)
        self.api_key = api_key
        self.base_url = base_url
        self.mode = mode
        self.pages = pages
        self.output_format = output_format
        self.split_pdf_charts = split_pdf_charts
        self.include_audit = include_audit
        self.include_html = include_html
        self.skip_empty = skip_empty
        self.timeout = timeout
        self._client = client
        self._async_client = async_client

    def lazy_load(self) -> Iterator[Document]:
        owns_client = self._client is None
        client = self._client or DeepChart(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        try:
            for idx, src in enumerate(self.sources):
                label = _source_label(src, idx)
                if _is_pdf_source(src, self.mode):
                    pdf_res = client.extract_pdf(
                        src,
                        pages=self.pages,
                        include_audit=self.include_audit,
                        include_html=self.include_html,
                    )
                    yield from _pdf_result_to_docs(
                        pdf_res,
                        source_label=label,
                        output_format=self.output_format,
                        split_pdf_charts=self.split_pdf_charts,
                        skip_empty=self.skip_empty,
                    )
                else:
                    img_res = client.extract(
                        src,
                        include_audit=self.include_audit,
                    )
                    yield from _image_result_to_docs(
                        img_res,
                        source_label=label,
                        output_format=self.output_format,
                        skip_empty=self.skip_empty,
                    )
        finally:
            if owns_client:
                client.close()

    async def alazy_load(self) -> AsyncIterator[Document]:
        owns_client = self._async_client is None
        client = self._async_client or AsyncDeepChart(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        try:
            for idx, src in enumerate(self.sources):
                label = _source_label(src, idx)
                if _is_pdf_source(src, self.mode):
                    pdf_res = await client.extract_pdf(
                        src,
                        pages=self.pages,
                        include_audit=self.include_audit,
                        include_html=self.include_html,
                    )
                    for doc in _pdf_result_to_docs(
                        pdf_res,
                        source_label=label,
                        output_format=self.output_format,
                        split_pdf_charts=self.split_pdf_charts,
                        skip_empty=self.skip_empty,
                    ):
                        yield doc
                else:
                    img_res = await client.extract(
                        src,
                        include_audit=self.include_audit,
                    )
                    for doc in _image_result_to_docs(
                        img_res,
                        source_label=label,
                        output_format=self.output_format,
                        skip_empty=self.skip_empty,
                    ):
                        yield doc
        finally:
            if owns_client:
                await client.aclose()
