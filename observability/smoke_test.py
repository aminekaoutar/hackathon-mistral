"""Send one traced agent turn to Langfuse, to check the setup end to end.

    python -m observability.smoke_test              # calls Mistral, needs MISTRAL_API_KEY
    python -m observability.smoke_test --fake-llm   # scripted replies, no Mistral call

It prints the trace URL. The trace has the structure the app's traces should have:

    answer-question       agent       input: the question, output: the answer
    ├── decide-next-step  generation  Mistral asks for the convert_day_to_date tool
    ├── convert_day_to_date  tool     input: the arguments, output: the date
    └── decide-next-step  generation  Mistral answers with the tool result
"""

import argparse
import json
import re
import time
import uuid
from datetime import date, timedelta

from mistralai.client import models as mistral_models

from observability import chat, langfuse, observe, propagate_attributes
from observability.tracing import TRACING_ON

FIRST_DAY = date(2011, 1, 29)  # d_1 in the M5 calendar
MAX_STEPS = 5
SYSTEM_PROMPT = (
    "You answer questions about the M5 Walmart sales data. "
    "Use the tools to look up facts instead of guessing. Answer in one sentence."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "convert_day_to_date",
            "description": "Calendar date of an M5 day id, for example d_1914.",
            "parameters": {
                "type": "object",
                "properties": {"day": {"type": "string", "description": "M5 day id, d_1 to d_1969"}},
                "required": ["day"],
            },
        },
    }
]


def convert_day_to_date(day: str) -> str:
    return (FIRST_DAY + timedelta(days=int(day.removeprefix("d_")) - 1)).isoformat()


TOOL_FUNCTIONS = {"convert_day_to_date": convert_day_to_date}


@observe(name="answer-question", as_type="agent", capture_input=False, capture_output=False)
def answer_question(question: str, *, model: str, session_id: str, client=None):
    # One trace per question; the session groups the questions of one conversation.
    with propagate_attributes(session_id=session_id, tags=["smoke-test"]):
        langfuse.update_current_span(input=question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        for _ in range(MAX_STEPS):
            # Every model call in the loop is its own generation, with the same stable name.
            response = chat(
                name="decide-next-step", client=client,
                model=model, messages=messages, tools=TOOLS, temperature=0,
            )
            message = response.choices[0].message
            messages.append(message)
            if not message.tool_calls:
                langfuse.update_current_span(output=message.content)
                return message.content
            for call in message.tool_calls:
                messages.append({
                    "role": "tool", "name": call.function.name,
                    "tool_call_id": call.id, "content": run_tool(call),
                })
        raise RuntimeError(f"No answer after {MAX_STEPS} model calls.")


def run_tool(call) -> str:
    """Run one tool call as a `tool` observation, a sibling of the generation that asked for it.

    A failing tool is recorded as an ERROR and its error is sent back to the model.
    """
    name = call.function.name
    arguments = call.function.arguments
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    with langfuse.start_as_current_observation(
        as_type="tool", name=name, input=arguments, metadata={"tool_call_id": call.id},
    ) as tool:
        try:
            result = TOOL_FUNCTIONS[name](**arguments)
        except Exception as error:  # the model gets the error and can retry
            result = f"Error: {error}"
            tool.update(level="ERROR", status_message=str(error))
        tool.update(output=result)
        return result


class ScriptedMistral:
    """Stands in for the Mistral client: asks for the tool once, then answers with its result.

    Replies are real mistralai response objects, so the tracing code runs as with Mistral.
    """

    def __init__(self):
        self.chat = self

    def complete(self, *, model, messages, **kwargs):
        match = re.search(r"d_\d+", str(messages[1]["content"]))  # the user question
        day = match.group() if match else "d_1"
        last = messages[-1]
        if (last["role"] if isinstance(last, dict) else last.role) == "tool":
            message = mistral_models.AssistantMessage(content=f"Day {day} is {last['content']}.")
            finish_reason, usage = "stop", (230, 14, 192)  # prompt, completion, cached prompt tokens
        else:
            arguments = json.dumps({"day": day})
            function = mistral_models.FunctionCall(name="convert_day_to_date", arguments=arguments)
            call = mistral_models.ToolCall(id=f"call_{uuid.uuid4().hex[:9]}", function=function)
            message = mistral_models.AssistantMessage(content="", tool_calls=[call])
            finish_reason, usage = "tool_calls", (205, 21, 0)
        prompt_tokens, completion_tokens, cached_tokens = usage
        return mistral_models.ChatCompletionResponse(
            id=uuid.uuid4().hex, object="chat.completion", model="mistral-small-2506",
            created=int(time.time()),
            usage=mistral_models.UsageInfo(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_tokens_details=mistral_models.PromptTokensDetails(cached_tokens=cached_tokens),
            ),
            choices=[
                mistral_models.ChatCompletionChoice(index=0, finish_reason=finish_reason, message=message)
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fake-llm", action="store_true", help="scripted replies instead of calling Mistral")
    parser.add_argument("--model", default="mistral-small-latest")
    parser.add_argument("--question", default="What calendar date is d_1914 in the M5 data?")
    args = parser.parse_args()

    if not TRACING_ON:
        raise SystemExit("Tracing is off: set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and "
                         "LANGFUSE_BASE_URL in .env (and LANGFUSE_TRACING_ENABLED is not false).")
    try:
        langfuse.auth_check()
    except Exception as error:
        raise SystemExit(f"Langfuse refused the keys or the URL in .env: {error}") from None

    trace_id = langfuse.create_trace_id()
    answer = answer_question(
        args.question, model=args.model, session_id=f"smoke-test-{uuid.uuid4().hex[:8]}",
        client=ScriptedMistral() if args.fake_llm else None,
        langfuse_trace_id=trace_id,  # read by @observe: sets the id of the trace it starts
    )
    langfuse.flush()  # short-lived script: send everything before exiting
    print(f"Answer: {answer}")
    print(f"Trace:  {langfuse.get_trace_url(trace_id=trace_id)}")


if __name__ == "__main__":
    main()
