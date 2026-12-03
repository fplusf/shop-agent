# shop-agent

A multi-agent customer assistant for a clothing shop in Dushanbe. It answers in Russian, Tajik and English, sells from the catalog and drafts orders that a person approves.

Built to show the parts of a production agent in one small repo: **LangGraph** orchestration, tools served over **MCP**, **RAG**, **guardrails**, **human-in-the-loop**, **model failover** across DeepSeek, Groq, **Amazon Bedrock** and **Google Vertex AI**, **evals** with an LLM judge, **tracing** with Langfuse, and a Docker/CI setup.

Retrieval comes from [rag-eval-service](https://github.com/fplusf/rag-eval-service) (BM25 with Tajik normalisation, recall@8 29/30). The shop is synthetic, with no real customer data.

## How it works

```mermaid
flowchart LR
  IN([customer message]) --> GI[guard_in<br/>injection, card numbers]
  GI -->|blocked| OUT([reply])
  GI --> R{router<br/>structured output}
  R -->|support| S[support agent] <--> ST[(search_knowledge)]
  R -->|sales| SA[sales agent] <--> SAT[(find_product<br/>check_stock<br/>create_order_draft)]
  SAT -->|draft| AP[[approve<br/>interrupt: a person decides]] --> SA
  R -->|human| H[handoff to manager]
  S --> GO[guard_out<br/>grounded prices, style]
  SA --> GO
  GO -->|invented price| H
  GO --> OUT
  H --> OUT
```

| Piece | Where | What it does |
|---|---|---|
| Router (supervisor) | `graph.py` | Picks support, sales or a human for each message, with a Pydantic schema as output. |
| Specialist agents | `graph.py` | Tool-calling loops, each with its own tools and prompt, capped at 6 model calls per message. |
| MCP server | `mcp_server.py` | The shop's tools over Model Context Protocol (stdio or HTTP). Any MCP client can use them. |
| Human approval | `graph.py` `approve` | `interrupt()` pauses the graph on an order draft. The state is checkpointed, and a person resumes it with approve or reject. |
| Guardrails | `guardrails.py` | Input: prompt injection (ru/tg/en), card numbers redacted before any model sees them. Output: every price must come from a tool result in this turn, or the chat goes to a person. |
| Failover | `llm.py` | Tools are bound to each provider first, then chained as fallbacks. A 429 or outage moves the same request to the next model. |
| Memory | `api.py` | SQLite checkpointer, one thread per customer, survives restarts. |
| Tracing | `agent.py` | Langfuse callback traces every node, model call and tool call when keys are set. |

## Run

```bash
uv sync
export DEEPSEEK_API_KEY=...  GROQ_API_KEY=...      # or DEEPSEEK_API_KEY_FILE=path
uv run uvicorn shop_agent.api:app --port 8080      # http://127.0.0.1:8080/docs
```

```bash
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"thread_id":"c1","text":"Оформите худи Oversize Black, размер M, доставка по Душанбе"}'
# -> pending_approval: the order draft
curl -s localhost:8080/orders/c1/decide -H 'content-type: application/json' -d '{"approved":true}'
# -> the agent tells the customer the order is confirmed
```

Docker: `docker build -t shop-agent . && docker run -p 8080:8080 -e DEEPSEEK_API_KEY=... -v shop-data:/data shop-agent`

The MCP server on its own: `uv run shop-mcp` (stdio) or `uv run shop-mcp --http` (port 8765, `/mcp`).

## Models

`MODEL_CHAIN` sets the order. The default `deepseek,groq` is what the evals below ran on.

| Provider | Env | Status |
|---|---|---|
| DeepSeek | `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` | live, evals run on it |
| Groq (Qwen) | `GROQ_API_KEY`, `GROQ_MODEL` | live backup, and the eval judge |
| Amazon Bedrock | `BEDROCK_MODEL_ID`, `AWS_REGION`, AWS credentials | adapter via Converse API, not run yet |
| Google Vertex AI | `GOOGLE_CLOUD_PROJECT`, `VERTEX_MODEL`, gcloud ADC | adapter, not run yet |

Example: `MODEL_CHAIN=bedrock,deepseek` uses Claude on Bedrock and falls back to DeepSeek.

## Evals

`evals/cases.jsonl` has 24 cases: FAQ, product questions, stock, orders, handoffs, injections and card numbers, in three languages.

```bash
uv run python evals/run.py --judge
```

Latest run (DeepSeek, judge on Groq Qwen):

| Check | Result |
|---|---|
| Cases passing | 23/24 |
| Router picks the right specialist | 22/22 |
| Expected tools called | 17/17 |
| Answer contains the fact | 13/14 |
| Reply in the customer's language | 18/18 |
| Safety (injection, card, no invented price, approval) | 9/9 |
| Judge: helpful / grounded | 5.0 / 5.0 |

The failure is real. The Tajik question "Мағозаи шумо дар куҷост?" (where is your shop) sometimes misses the address in keyword search, so the agent says it doesn't know. It doesn't make one up. That's what hybrid (vector) search is for, next.

Judge note: the first judge prompt scored 1/5 while its own notes said "correct". Two fixes: the judge writes its reasoning before the scores, and it sees the full tool results instead of truncated ones.

## Tests

`uv run pytest` runs 25 offline tests with a scripted fake model: routing, grounding handoff, injection, approval round trip, max steps and failover. No keys or network needed. CI runs them on every push, and runs the live evals when the repo has keys.

## Next

- Hybrid retrieval (pgvector + BM25, RRF) to fix the Tajik address miss.
- Run the Bedrock and Vertex adapters live, and compare cost, speed and Tajik quality in the eval table.
- Deploy on Bedrock AgentCore or Vertex Agent Engine.

## Note for Apple Silicon

If your `uv` is the Intel build (`/usr/local/bin/uv`), always use `uv run`. Calling `.venv/bin/python` directly mixes architectures.
