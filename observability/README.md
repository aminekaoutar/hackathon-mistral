# Tracing with Langfuse

Every Mistral call made through this package is recorded in Langfuse: the messages sent, the reply
(with thinking and tool calls), the model, the token usage and the errors. One question to the app
becomes one trace you can open, filter, score and compare.

## Set up

1. Python 3.11 or newer, then `pip install -r requirements.txt` from the repo root.
2. In `.env` (never committed):

   ```bash
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_BASE_URL=https://cloud.langfuse.com   # the URL of our Langfuse project
   MISTRAL_API_KEY=...
   ```

   The keys are in the Langfuse project under Settings > API Keys. `LANGFUSE_HOST` from
   `.env.example` still works, but the SDK has deprecated it: prefer `LANGFUSE_BASE_URL`.
3. Check it: `python -m observability.smoke_test` sends one question to Mistral and prints the trace
   URL. Add `--fake-llm` to use scripted replies instead of Mistral credits.

Without Langfuse keys, tracing is off and the code runs as usual.

To try it without an account: `uvx langfuse-lite serve --db /tmp/langfuse-lite.db`, then
`LANGFUSE_BASE_URL=http://localhost:3000`, any value for the two keys, and open
http://localhost:3000.

## How to trace your code

```python
from observability import chat, langfuse, observe, propagate_attributes

@observe(name="answer-question", as_type="agent", capture_input=False, capture_output=False)
def answer_question(question: str, session_id: str) -> str:
    with propagate_attributes(session_id=session_id):
        langfuse.update_current_span(input=question)
        response = chat(
            name="generate-answer",
            model="mistral-small-latest",
            messages=[{"role": "user", "content": question}],
        )
        answer = response.choices[0].message.content
        langfuse.update_current_span(output=answer)
        return answer
```

`observability/smoke_test.py` is a complete example: an agent loop with a tool.

- **One trace per unit of work**: one chat turn, one agent run, one forecast explanation. Decorate
  its entry point with `@observe`. Its input and output become the trace's, so set them to what a
  reviewer needs to see (the question and the answer), not every function argument.
- **Every Mistral call goes through `chat()`, `chat_async()` or `stream_chat()`**, with a `name`.
  In an agent loop, each call is its own generation, with the same name each time.
- **Names are an API**: evaluators, dashboards and filters select observations by name. Use the
  action, verb first (`classify-question`, `generate-answer`), and keep it stable. No model names,
  ids or counters in names; put those in `metadata`.
- **Types**: `as_type="agent"` for the step that decides what to do, `"tool"` for a tool the model
  calls (see `run_tool` in the smoke test), `"retriever"` for a lookup such as a ClickHouse query
  that only reads, `"span"` for other steps.
- **Chat**: give every turn of a conversation the same `session_id` (and `user_id` if there are
  users) with `propagate_attributes`. The Sessions view then shows the whole conversation.
- **Scripts**: call `langfuse.flush()` before a short script exits, or the last traces can be lost.
- **Environment**: traces are tagged `development` by default. Set
  `LANGFUSE_TRACING_ENVIRONMENT=production` for the demo, so test runs stay out of its numbers.
- **Release**: each trace records the git commit it ran from (or `LANGFUSE_RELEASE`), so you can
  compare quality and cost between commits.

## What is recorded

| On | What |
| --- | --- |
| Each generation | Messages and tool definitions sent, model that answered, parameters, reply with thinking and tool calls, tokens (uncached input, cached input, output), finish reason, Mistral response id |
| Levels | `WARNING` when a reply was cut by `max_tokens` or the context window, `ERROR` when a call raised |
| Streams | Time to first token, the full reply once the stream is read |
| Everywhere | The values of secret-looking variables (`*KEY*`, `*SECRET*`, `*PASSWORD*`, `*TOKEN*`) are replaced with `[REDACTED]` before anything leaves the machine |

## Costs

Langfuse computes cost from the token counts and the model's price. Its built-in prices cover
OpenAI, Anthropic and Google models. If Project Settings > Models has no entry for the Mistral
models we use, add one per model, with a match pattern such as
`(?i)^mistral-small(-latest|-\d{4})?$` and prices for `input`, `input_cached_tokens` and `output`
taken from Mistral's pricing page. Tokens are recorded either way.
