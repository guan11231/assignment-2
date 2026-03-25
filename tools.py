import os
from dataclasses import dataclass
from typing import Any, Dict, List

import requests


@dataclass
class ToolResult:
    ok: bool
    content: str
    should_stop: bool = False


class SearchTool:
    def __init__(self, tavily_api_key: str | None = None) -> None:
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")
        self.url = "https://api.tavily.com/search"

    def run(self, query: str) -> ToolResult:
        if not self.tavily_api_key:
            return ToolResult(
                ok=False,
                content=(
                    "Search tool is not configured. Set TAVILY_API_KEY in .env "
                    "to enable Tavily search."
                ),
            )

        try:
            response = requests.post(
                self.url,
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": 5,
                },
                timeout=20,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            return ToolResult(
                ok=False,
                content=f"Search request failed: {exc}",
            )
        except ValueError:
            return ToolResult(
                ok=False,
                content="Search request failed: Tavily returned invalid JSON.",
            )

        return ToolResult(ok=True, content=self._format_results(data))

    def _format_results(self, data: Dict[str, Any]) -> str:
        results: List[Dict[str, Any]] = data.get("results", [])
        if not results:
            return "No results found."

        lines = []
        for item in results:
            title = item.get("title", "Untitled")
            content = item.get("content", "")
            url = item.get("url", "")
            lines.append(f"{title}: {content} ({url})")
        return "\n".join(lines)
