import os
import re
from dataclasses import dataclass
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from tools import SearchTool, ToolResult

load_dotenv()


SYSTEM_PROMPT = """You are a general-purpose ReAct agent.
Your job is to solve diverse user questions by reasoning step by step and using tools when needed.
You must follow a ReAct loop:
Thought -> Action -> Observation -> Reflection -> next Thought

You have one tool:
- Search[query]: use this tool to look up external information.

Core rules:
1. Be a general-purpose agent. Do not assume the question belongs to a fixed category.
2. Think step by step and break down multi-step questions before answering.
3. If a search result is missing, irrelevant, too broad, or too narrow, reflect and try a better query.
4. Never invent or hallucinate an Observation. You may only use information that comes from the tool output.
5. Every tool use must follow this exact format:
Action: Search[your query]
6. When you have enough information to answer, end with this exact format:
Final Answer: your answer here
7. Do not write fake tool outputs yourself. Observations come only after the tool is called.
8. Do not use Action for math, comparison, summarization, or writing. If you already have enough information, think briefly and then output Final Answer directly.

One-shot example:
User: Which city is higher above sea level, Denver or Mexico City, and by about how much?
Thought: I need the elevation of Denver and the elevation of Mexico City before I can compare them.
Action: Search[Denver elevation in meters]
Observation: No results found.
Reflection: That search was too narrow or poorly phrased. I should try a broader query with the city and elevation together.
Thought: I still need Denver's elevation, so I will try a broader search query.
Action: Search[Denver Colorado elevation]
Observation: Denver elevation is about 1,609 meters above sea level.
Thought: Now I need Mexico City's elevation so I can compare the two values.
Action: Search[Mexico City elevation above sea level]
Observation: Mexico City elevation is about 2,240 meters above sea level.
Thought: I have both elevations. I should subtract Denver's elevation from Mexico City's elevation and report which city is higher.
Final Answer: Mexico City is higher above sea level than Denver by about 631 meters.

Follow the same pattern for the real user question. Use the tool when needed, reflect after weak results, and only give a Final Answer once the available observations are sufficient.
"""


ACTION_PATTERN = re.compile(r"Action:\s*Search\[(.*?)\]", re.DOTALL)
ANY_ACTION_PATTERN = re.compile(r"Action:\s*(.+)")
FINAL_ANSWER_PATTERN = re.compile(r"Final Answer:\s*(.*)", re.DOTALL)


@dataclass
class AgentResult:
    question: str
    answer: str
    trace: str


class ReActAgent:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_iterations: int = 5,
        search_tool: Optional[SearchTool] = None,
    ) -> None:
        self.model = model
        self.max_iterations = max_iterations
        self.search_tool = search_tool or SearchTool()
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None

    def run(self, question: str) -> AgentResult:
        scratchpad: List[str] = []
        previous_actions: List[str] = []

        for iteration in range(1, self.max_iterations + 1):
            assistant_text = self._call_llm(question, scratchpad)
            scratchpad.append(assistant_text.strip())

            final_answer = self._extract_final_answer(assistant_text)
            if final_answer:
                return AgentResult(
                    question=question,
                    answer=final_answer,
                    trace=self._format_trace(question, scratchpad),
                )

            action = self._extract_action(assistant_text)
            if not action:
                if "Invalid action format." in assistant_text:
                    recovery_text = self._force_final_answer(question, scratchpad)
                    scratchpad.append(recovery_text.strip())
                    recovered_answer = self._extract_final_answer(recovery_text)
                    if recovered_answer:
                        return AgentResult(
                            question=question,
                            answer=recovered_answer,
                            trace=self._format_trace(question, scratchpad),
                        )
                    continue
                scratchpad.append(
                    "Reflection: I did not produce a valid action or final answer. "
                    "I should either use Search[...] or provide Final Answer."
                )
                continue

            tool_result = self.search_tool.run(action)
            scratchpad.append(f"Observation: {tool_result.content}")

            reflection = self._build_reflection(action, previous_actions, tool_result)
            if reflection:
                scratchpad.append(f"Reflection: {reflection}")

            previous_actions.append(action)

            if tool_result.should_stop:
                return AgentResult(
                    question=question,
                    answer=tool_result.content,
                    trace=self._format_trace(question, scratchpad),
                )

        return AgentResult(
            question=question,
            answer="Unable to complete the task within 5 iterations.",
            trace=self._format_trace(
                question,
                [*scratchpad, "Final Answer: Unable to complete the task within 5 iterations."],
            ),
        )

    def _call_llm(self, question: str, scratchpad: List[str]) -> str:
        if not self.client:
            return (
                "Final Answer: OPENAI_API_KEY is not configured. "
                "Add it to .env before running the agent."
            )

        user_prompt = self._build_user_prompt(question, scratchpad)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                stop=["Observation:"],
            )
        except Exception as exc:
            return f"Final Answer: LLM request failed: {exc}"

        raw_text = response.choices[0].message.content or ""
        return self._apply_stop_logic(raw_text)

    def _build_user_prompt(self, question: str, scratchpad: List[str]) -> str:
        if not scratchpad:
            return f"User: {question}"
        return f"User: {question}\n" + "\n".join(scratchpad)

    def _force_final_answer(self, question: str, scratchpad: List[str]) -> str:
        if not self.client:
            return (
                "Final Answer: OPENAI_API_KEY is not configured. "
                "Add it to .env before running the agent."
            )

        user_prompt = (
            f"{self._build_user_prompt(question, scratchpad)}\n"
            "You already have the full reasoning trace above. "
            "The previous step used an invalid action format. "
            "Do not output any Action. Based only on the existing observations, "
            "respond now with exactly one line in this format:\n"
            "Final Answer: <answer>"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
        except Exception as exc:
            return f"Final Answer: LLM request failed: {exc}"

        raw_text = response.choices[0].message.content or ""
        final_answer = self._extract_final_answer(raw_text)
        if final_answer is not None:
            return f"Final Answer: {final_answer}"
        return (
            "Final Answer: Unable to recover a final answer after an invalid action. "
            "Please review the observations."
        )

    def _extract_action(self, text: str) -> Optional[str]:
        match = ACTION_PATTERN.search(text)
        if not match:
            return None
        return match.group(1).strip()

    def _extract_final_answer(self, text: str) -> Optional[str]:
        match = FINAL_ANSWER_PATTERN.search(text)
        if not match:
            return None
        return match.group(1).strip()

    def _apply_stop_logic(self, text: str) -> str:
        final_answer = self._extract_final_answer(text)
        if final_answer is not None:
            return f"Final Answer: {final_answer}"

        invalid_action = self._extract_invalid_action(text)
        if invalid_action is not None:
            prefix = text.split("Action:", 1)[0].rstrip()
            reflection = (
                "Reflection: Invalid action format. The only allowed action is "
                "Search[query]. If the available observations are already enough, "
                "output Final Answer instead of a fake action."
            )
            if prefix:
                return f"{prefix}\n{reflection}"
            return reflection

        action_match = ACTION_PATTERN.search(text)
        if not action_match:
            return text.strip()

        action_line = f"Action: Search[{action_match.group(1).strip()}]"
        prefix = text[: action_match.start()].rstrip()
        if prefix:
            return f"{prefix}\n{action_line}"
        return action_line

    def _extract_invalid_action(self, text: str) -> Optional[str]:
        any_action_match = ANY_ACTION_PATTERN.search(text)
        if not any_action_match:
            return None
        if ACTION_PATTERN.search(text):
            return None
        return any_action_match.group(1).strip()

    def _build_reflection(
        self,
        action: str,
        previous_actions: List[str],
        tool_result: ToolResult,
    ) -> Optional[str]:
        if not tool_result.ok:
            return (
                "The tool did not return usable results. I should adjust the query, "
                "use broader wording, or explain the limitation if the missing key blocks me."
            )
        if action in previous_actions:
            return "I repeated the same search. I should try a narrower or alternative query."
        if "no results" in tool_result.content.lower():
            return "The query was not effective. I should try different keywords."
        return None

    def _format_trace(self, question: str, scratchpad: List[str]) -> str:
        return "\n".join([f"User: {question}", *scratchpad])
