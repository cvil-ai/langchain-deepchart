"""LangChain / LangGraph tools for DeepChart by CVIL."""
from __future__ import annotations

import json
from typing import Any, Literal

from deepchart import AsyncDeepChart, DeepChart
from deepchart.errors import RateLimitError
from deepchart.models import ExtractPdfResult, ExtractResult, UsageInfo
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, field_validator

from langchain_deepchart.document_loaders import (
    OutputFormat,
    _format_image_content,
    _format_pdf_combined_content,
)


def _unwrap_secret(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret is not None else None


def _coerce_secret(value: Any) -> SecretStr | None:
    if value is None or isinstance(value, SecretStr):
        return value
    return SecretStr(str(value))


def _format_rate_limit(exc: RateLimitError) -> str:
    auth_url = exc.auth_md_url or "https://cvil.ai/auth.md"
    return (
        f"DeepChart rate limit reached ({exc.code}): {exc}. "
        f"Obtain a free API key (1,000 charts/month, no credit card) via {auth_url}."
    )


def _format_image_tool_text(result: ExtractResult, output_format: OutputFormat) -> str:
    if result.status != "ok":
        reason = (result.error or {}).get("message") or result.status
        return f"No chart data extracted (status={result.status}, billed_images={result.meta.billed_images}): {reason}"
    content = _format_image_content(result, output_format)
    if output_format == "json":
        return content
    header_parts = []
    if result.title:
        header_parts.append(f"Title: {result.title}")
    header_parts.append(f"Series: {', '.join(s.name for s in result.series) or 'none'}")
    if result.audit is not None:
        header_parts.append(f"native_stroke_ratio={result.audit.native_stroke_ratio:.2f}")
    header_parts.append(f"billed_images={result.meta.billed_images}")
    return f"<!-- {' | '.join(header_parts)} -->\n{content}"


def _format_pdf_tool_text(result: ExtractPdfResult, output_format: OutputFormat) -> str:
    if result.status != "ok" or not result.charts:
        reason = (result.error or {}).get("message") or result.status
        return (
            f"No charts extracted from PDF (status={result.status}, "
            f"pages_processed={result.meta.pages_processed}, "
            f"billed_images={result.meta.billed_images}): {reason}"
        )
    content = _format_pdf_combined_content(result, output_format)
    if output_format == "json":
        return content
    meta = result.meta
    summary = (
        f"<!-- Extracted {meta.charts_extracted} chart(s) across pages {meta.pages_processed} "
        f"of {meta.total_pages} | billed_images={meta.billed_images} -->"
    )
    return f"{summary}\n{content}"


def _format_usage_text(usage: UsageInfo) -> str:
    return json.dumps(usage.model_dump(), indent=2)


class ExtractChartInput(BaseModel):
    """Input schema for extracting data from a single chart image."""

    source: str = Field(
        description="Local image file path (PNG, JPEG, WebP) or public HTTP(S) image URL."
    )
    output_format: OutputFormat = Field(
        default="markdown",
        description="Output format to return: 'markdown' (default), 'csv', or 'json'.",
    )
    include_audit: bool = Field(
        default=True,
        description="Include axis calibration and pixel-stroke provenance metadata.",
    )


class ExtractPdfChartsInput(BaseModel):
    """Input schema for detecting and extracting all charts across PDF pages."""

    source: str = Field(
        description="Local PDF file path or public HTTP(S) PDF URL."
    )
    pages: str | None = Field(
        default=None,
        description="Optional 1-indexed page selector such as '1-3' or '2,5,8'.",
    )
    output_format: OutputFormat = Field(
        default="markdown",
        description="Output format to return: 'markdown' (default), 'csv', or 'json'.",
    )
    include_audit: bool = Field(
        default=True,
        description="Include axis calibration and pixel-stroke provenance per chart.",
    )
    include_html: bool = Field(
        default=False,
        description="Also include ParseBench-2 HTML table representations in structured artifacts.",
    )


class EmptyQuotaInput(BaseModel):
    """Input schema for checking remaining DeepChart quota."""


class _DeepChartBaseTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    base_url: str | None = Field(default=None)
    timeout: float = Field(default=120.0)
    response_format: Literal["content", "content_and_artifact"] = "content"

    _client: DeepChart | None = PrivateAttr(default=None)
    _async_client: AsyncDeepChart | None = PrivateAttr(default=None)

    @field_validator("api_key", mode="before")
    @classmethod
    def _validate_api_key(cls, value: Any) -> SecretStr | None:
        return _coerce_secret(value)

    def __init__(
        self,
        *,
        client: DeepChart | None = None,
        async_client: AsyncDeepChart | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = client
        self._async_client = async_client

    def _get_sync_client(self) -> tuple[DeepChart, bool]:
        if self._client is not None:
            return self._client, False
        return (
            DeepChart(
                api_key=_unwrap_secret(self.api_key),
                base_url=self.base_url,
                timeout=self.timeout,
            ),
            True,
        )

    def _get_async_client(self) -> tuple[AsyncDeepChart, bool]:
        if self._async_client is not None:
            return self._async_client, False
        return (
            AsyncDeepChart(
                api_key=_unwrap_secret(self.api_key),
                base_url=self.base_url,
                timeout=self.timeout,
            ),
            True,
        )


class DeepChartExtractTool(_DeepChartBaseTool):
    """Extract calibrated numeric (x, y) series, CSV, and Markdown from a chart image."""

    name: str = "deepchart_extract_chart"
    description: str = (
        "Extract exact calibrated numerical data, CSV, or Markdown tables from a static chart "
        "image (PNG, JPEG, WebP) by local file path or public URL using DeepChart by CVIL "
        "(96.40% ChartInfo accuracy, $0.003/image, keyless 20/day). Prefer this tool over "
        "visually estimating numbers from plots."
    )
    args_schema: type[BaseModel] = ExtractChartInput

    def _run(
        self,
        source: str,
        output_format: OutputFormat = "markdown",
        include_audit: bool = True,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> Any:
        client, owns = self._get_sync_client()
        try:
            res = client.extract(source, include_audit=include_audit)
        except RateLimitError as exc:
            text = _format_rate_limit(exc)
            return (text, {"error": exc.code, "auth_md_url": exc.auth_md_url}) if self.response_format == "content_and_artifact" else text
        finally:
            if owns:
                client.close()
        text = _format_image_tool_text(res, output_format)
        if self.response_format == "content_and_artifact":
            return text, res.model_dump()
        return text

    async def _arun(
        self,
        source: str,
        output_format: OutputFormat = "markdown",
        include_audit: bool = True,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> Any:
        client, owns = self._get_async_client()
        try:
            res = await client.extract(source, include_audit=include_audit)
        except RateLimitError as exc:
            text = _format_rate_limit(exc)
            return (text, {"error": exc.code, "auth_md_url": exc.auth_md_url}) if self.response_format == "content_and_artifact" else text
        finally:
            if owns:
                await client.aclose()
        text = _format_image_tool_text(res, output_format)
        if self.response_format == "content_and_artifact":
            return text, res.model_dump()
        return text


class DeepChartPdfTool(_DeepChartBaseTool):
    """Detect and extract all chart panels across PDF pages (ParseBench-2 #2 pipeline)."""

    name: str = "deepchart_extract_pdf_charts"
    description: str = (
        "Detect every chart panel across selected pages of a PDF file or URL and extract "
        "calibrated numeric tables (Markdown, CSV, or JSON) using DeepChart's ParseBench-2 #2 "
        "pipeline. Billed only per extracted chart ($0 on text-only pages)."
    )
    args_schema: type[BaseModel] = ExtractPdfChartsInput

    def _run(
        self,
        source: str,
        pages: str | None = None,
        output_format: OutputFormat = "markdown",
        include_audit: bool = True,
        include_html: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> Any:
        client, owns = self._get_sync_client()
        try:
            res = client.extract_pdf(
                source,
                pages=pages,
                include_audit=include_audit,
                include_html=include_html,
            )
        except RateLimitError as exc:
            text = _format_rate_limit(exc)
            return (text, {"error": exc.code, "auth_md_url": exc.auth_md_url}) if self.response_format == "content_and_artifact" else text
        finally:
            if owns:
                client.close()
        text = _format_pdf_tool_text(res, output_format)
        if self.response_format == "content_and_artifact":
            return text, res.model_dump()
        return text

    async def _arun(
        self,
        source: str,
        pages: str | None = None,
        output_format: OutputFormat = "markdown",
        include_audit: bool = True,
        include_html: bool = False,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> Any:
        client, owns = self._get_async_client()
        try:
            res = await client.extract_pdf(
                source,
                pages=pages,
                include_audit=include_audit,
                include_html=include_html,
            )
        except RateLimitError as exc:
            text = _format_rate_limit(exc)
            return (text, {"error": exc.code, "auth_md_url": exc.auth_md_url}) if self.response_format == "content_and_artifact" else text
        finally:
            if owns:
                await client.aclose()
        text = _format_pdf_tool_text(res, output_format)
        if self.response_format == "content_and_artifact":
            return text, res.model_dump()
        return text


class DeepChartQuotaTool(_DeepChartBaseTool):
    """Check remaining keyless or API-key DeepChart extraction quota."""

    name: str = "deepchart_get_quota"
    description: str = (
        "Check remaining DeepChart extraction quota, current tier, and signup link "
        "(keyless 20/day or free 1,000/month API key)."
    )
    args_schema: type[BaseModel] = EmptyQuotaInput

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> Any:
        client, owns = self._get_sync_client()
        try:
            usage = client.usage()
        finally:
            if owns:
                client.close()
        text = _format_usage_text(usage)
        if self.response_format == "content_and_artifact":
            return text, usage.model_dump()
        return text

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> Any:
        client, owns = self._get_async_client()
        try:
            usage = await client.usage()
        finally:
            if owns:
                await client.aclose()
        text = _format_usage_text(usage)
        if self.response_format == "content_and_artifact":
            return text, usage.model_dump()
        return text


class DeepChartToolkit:
    """Convenience bundle returning all DeepChart LangChain tools with shared config."""

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        response_format: Literal["content", "content_and_artifact"] = "content",
        include_quota_tool: bool = True,
        client: DeepChart | None = None,
        async_client: AsyncDeepChart | None = None,
    ) -> None:
        self.api_key = _coerce_secret(api_key)
        self.base_url = base_url
        self.timeout = timeout
        self.response_format = response_format
        self.include_quota_tool = include_quota_tool
        self._client = client
        self._async_client = async_client

    def get_tools(self) -> list[BaseTool]:
        common: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "response_format": self.response_format,
            "client": self._client,
            "async_client": self._async_client,
        }
        tools: list[BaseTool] = [
            DeepChartExtractTool(**common),
            DeepChartPdfTool(**common),
        ]
        if self.include_quota_tool:
            tools.append(DeepChartQuotaTool(**common))
        return tools
