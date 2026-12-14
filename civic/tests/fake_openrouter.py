"""A scripted OpenRouter chat endpoint over ``httpx.MockTransport``: the reader answers each question from a table, the
equivalence check from another, and a test can override the reply of any attempt."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

ANSWER_PROMPT_MARK = "You answer questions about one document"
_QUESTION = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


def chat_response(content: str, provider: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"provider": provider, "choices": [{"message": {"content": content}}]})


@dataclass
class FakeOpenRouter:
    """``answers`` maps a question to the reader's answer (unlisted: ``NOT STATED``); ``same`` maps a question to the
    equivalence verdict. ``override(attempt_index, body)`` may return a response that replaces the scripted one."""

    provider: str | None = "DeepInfra"
    answers: dict[str, str] = field(default_factory=dict)
    same: dict[str, bool] = field(default_factory=dict)
    override: Callable[[int, dict], httpx.Response | None] | None = None
    requests: list[dict] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.override is not None:
            replaced = self.override(len(self.requests) - 1, body)
            if replaced is not None:
                return replaced
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        if system.startswith(ANSWER_PROMPT_MARK):
            questions = _QUESTION.findall(user.split("Questions:\n", 1)[1])
            entries = [
                {"id": int(number), "answer": self.answers.get(text, "NOT STATED")} for number, text in questions
            ]
            return chat_response(json.dumps({"answers": entries}), self.provider)
        items = json.loads(user)
        verdicts = [{"id": item["id"], "same": self.same[item["question"]]} for item in items]
        return chat_response(f"```json\n{json.dumps({'verdicts': verdicts})}\n```", self.provider)
