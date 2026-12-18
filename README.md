# Customer Support AI Agent

An educational customer-support assistant built with FastAPI, LangChain, LangGraph, Groq, and retrieval-augmented generation (RAG). It classifies incoming tickets, routes them to delivery, refund, billing, or general-support flows, and uses a human approval step for billing escalations.

> **Demo only:** Order records and policies are hard-coded examples. The app does not connect to a real order system or issue refunds or payments.

## What it does

- Classifies each question by category, priority, and department.
- Looks up simulated order statuses and retrieves relevant delivery, refund, and billing policy text.
- Uses a LangGraph workflow to route the request to the appropriate support flow.
- Pauses billing escalations for human review; no payment action is performed.
- Includes a small browser chat UI and an optional LangSmith classification evaluation.

## Requirements

- Python 3.10 or newer
- A Groq API key

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your-groq-api-key

# Optional: defaults to groq:openai/gpt-oss-20b
MODEL_NAME=groq:openai/gpt-oss-20b

# Optional: required to authorize the billing review endpoint
REVIEW_API_KEY=replace-with-a-private-review-key
```

The first application startup downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding model.

## Run the application

Before starting the app, reconcile the UI file layout: `app.py` mounts a `static/` directory and serves `static/index.html`, but `index.html`, `style.css`, and `script.js` are currently at the repository root. Since FastAPI checks the mounted directory during import, the current checkout will fail to start until the UI files are moved into `static/` or the app paths are updated.

Once the layout is corrected, start the API with:

```bash
uvicorn app:app --reload
```

The API is available at `http://127.0.0.1:8000`; FastAPI's interactive API documentation is at `http://127.0.0.1:8000/docs`.

## API

### `POST /chat`

Submit a support question:

```json
{
  "question": "Where is my order A1001?"
}
```

The response includes a `thread_id`, the classified `ticket`, a `status`, and a support `response`. Billing questions return `status: "pending_review"` and a review reference.

### `POST /review/{thread_id}`

Resume a pending billing review. This endpoint requires `REVIEW_API_KEY` to be set and sent in the `X-Review-Key` header:

```json
{
  "decision": "yes"
}
```

`decision` must be `"yes"` or `"no"`. Approval only reports that the demo escalation was approved; it does not initiate a real-world action.

## Optional LangSmith tools

The `langchain_langgraph_langsmith_lab.ipynb` notebook demonstrates the project components and LangSmith tracing. Configure `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true`, and `LANGSMITH_PROJECT` in the environment to use tracing.

Run the standalone tracing example with:

```bash
python test_langsmith.py
```

Running `python app.py` starts the optional classification evaluation, not the web server. It uses LangSmith to create or reuse the `customer-support-classification-demo` dataset and requires LangSmith credentials.

## Project files

- `app.py` — FastAPI app, LangGraph workflow, simulated data, and evaluation entry point.
- `index.html`, `style.css`, `script.js` — browser chat interface.
- `langchain_langgraph_langsmith_lab.ipynb` — interactive LangChain, LangGraph, and LangSmith lab.
- `test_langsmith.py` — standalone LangSmith tracing example.
- `requirements.txt` — Python dependencies.

## Conclusion

This project demonstrates an end-to-end customer-support AI workflow, from ticket classification and policy retrieval to order lookup and human-approved billing escalation. It provides a practical foundation for experimenting with LangChain, LangGraph, Groq, RAG, FastAPI, and LangSmith. The simulated data and demo review flow keep it safe for learning and experimentation without connecting to real customer or payment systems.
