from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
import re
import traceback
from uuid import uuid4
from contextlib import asynccontextmanager
from typing import Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

load_dotenv()
ORDERS = {
    'A1001': {'status': 'shipped', 'days_since_order': 12},
    'A1002': {'status': 'delivered', 'days_since_order': 3},
}
POLICIES = [
    Document(page_content='Refund policy. Customers may request a refund within 30 days of delivery. If an order has not arrived 10 days after the order date, the customer may choose a full refund or a free replacement. Approved refunds are paid to the original payment method within 5 to 7 business days.', metadata={'source': 'refund_policy'}),
    Document(page_content='Delivery policy. Standard delivery takes 3 to 7 business days. Customers receive a tracking number by email when an order ships. Delivery address changes are possible only before the order ships.', metadata={'source': 'delivery_policy'}),
    Document(page_content='Billing policy. Duplicate charges and payment disputes are handled by the billing team and must be reviewed by a human agent before any money is returned.', metadata={'source': 'billing_policy'}),
]

class Ticket(BaseModel):
    category: Literal['delivery', 'refund', 'billing', 'other']
    priority: Literal['low', 'medium', 'high']
    department: str

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

class ReviewRequest(BaseModel):
    decision: Literal['yes', 'no']

class SupportState(TypedDict, total=False):
    question: str
    ticket: dict
    context: str
    response: str
@tool
def get_order_status(order_id: str) -> str:
    """Look up a simulated order by its ID."""
    return str(ORDERS.get(order_id.upper(), 'Order not found.'))

@tool
def search_policy(query: str) -> str:
    """Retrieve relevant refund, delivery and billing policies."""
    return '\n'.join(f"[{d.metadata['source']}] {d.page_content}" for d in retriever.invoke(query))

def classify(state):
    ticket = classifier.invoke({
        "question": state["question"]
    }).model_dump()

    return {"ticket": ticket}


def lookup_order(state):
    ids = re.findall(r'\bA\d+\b', state['question'], re.I)
    order = get_order_status.invoke({'order_id': ids[0]}) if ids else 'No order ID provided; ask for it if needed.'
    return {'context': order + '\n' + search_policy.invoke({'query': 'delivery policy'})}


def retrieve_policy(state):
    return {'context': search_policy.invoke({'query': state['question']})}


def generate(state):
    return {'response': answer_chain.invoke({'question': state['question'], 'context': state['context']})}


def human_review(state):
    decision = interrupt({'question': state['question'], 'ask': 'Approve escalation to billing?'})
    return {'response': 'Escalation approved for billing review (demo only).' if decision == 'yes' else 'Escalation not approved. No payment action was taken.'}


def other_support(state):
    result = agent.invoke({'messages': [{'role': 'user', 'content': state['question']}]}, config={'recursion_limit': 12})
    return {'response': str(result['messages'][-1].content)}

@asynccontextmanager
async def lifespan(app):
    global retriever, classifier, answer_chain, agent, graph
    if not os.getenv('GROQ_API_KEY'):
        raise RuntimeError('Set GROQ_API_KEY in .env before starting.')
    model = init_chat_model(os.getenv('MODEL_NAME', 'groq:openai/gpt-oss-20b'), temperature=0)
    chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(POLICIES)
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    retriever = InMemoryVectorStore.from_documents(chunks, embeddings).as_retriever(search_kwargs={'k': 2})
    classifier = ChatPromptTemplate.from_messages([
        ('system', 'Classify the support ticket. Billing disputes or duplicate charges take precedence over refund and delivery. Return category, priority and department.'),
        ('human', '{question}')
    ]) | model.with_structured_output(Ticket)
    answer_chain = ChatPromptTemplate.from_messages([
        ('system', 'You are a professional customer support assistant. Use only supplied context. Do not invent facts, approve refunds, or claim actions were performed. Ask for missing details. Cite policy source names when relevant.'),
        ('human', 'Context: {context}\nQuestion: {question}')
    ]) | model | StrOutputParser()
    agent = create_agent(model=model, tools=[get_order_status, search_policy], system_prompt='Use tools for policy and order facts. Do not invent facts or approve payments. Ask for clarification when necessary. All data is simulated.')
    builder = StateGraph(SupportState)
    for fn in [classify, lookup_order, retrieve_policy, generate, human_review, other_support]:
        builder.add_node(fn.__name__, fn)
    builder.add_edge(START, 'classify')
    builder.add_conditional_edges('classify', lambda s: s['ticket']['category'], {'delivery': 'lookup_order', 'refund': 'retrieve_policy', 'billing': 'human_review', 'other': 'other_support'})
    builder.add_edge('lookup_order', 'generate')
    builder.add_edge('retrieve_policy', 'generate')
    for node in ['generate', 'human_review', 'other_support']:
        builder.add_edge(node, END)
    graph = builder.compile(checkpointer=InMemorySaver())
    yield

app = FastAPI(title='Customer Support AI Agent', version='1.0', lifespan=lifespan)
BASE_DIR = Path(__file__).resolve().parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)
@app.get("/")
def home():
    return FileResponse(
        BASE_DIR / "static" / "index.html"
    )
def format_result(result, thread_id):
    pending = result.get('__interrupt__', ())
    return {'thread_id': thread_id, 'ticket': result.get('ticket'), 'status': 'pending_review' if pending else 'completed', 'response': 'Waiting for human review.' if pending else result.get('response'), 'review': pending[0].value if pending else None}

@app.post('/chat')
def chat(body: ChatRequest):
    thread_id = str(uuid4())
    try:
        result = graph.invoke({'question': body.question}, {'configurable': {'thread_id': thread_id}})
        return format_result(result, thread_id)
    except Exception as exc:
        traceback.print_exc()
    raise HTTPException(
        status_code=502,
        detail="Support pipeline failed. Check terminal logs."
    ) from exc
@app.post('/review/{thread_id}')
def review(thread_id: str, body: ReviewRequest, x_review_key: str = Header(default='')):
    key = os.getenv('REVIEW_API_KEY')
    if not key or x_review_key != key:
        raise HTTPException(403, 'Reviewer authorization required.')
    config = {'configurable': {'thread_id': thread_id}}
    snapshot = graph.get_state(config)
    if not any(task.interrupts for task in snapshot.tasks):
        raise HTTPException(404, 'No pending review found.')
    return format_result(graph.invoke(Command(resume=body.decision), config), thread_id)

# Optional LangSmith evaluation: python app.py
if __name__ == '__main__':
    import asyncio
    from langsmith import Client, evaluate
    examples = [('Where is my parcel?', 'delivery'), ('Track A1001', 'delivery'), ('I want a refund', 'refund'), ('Can I get my money back for a late order?', 'refund'), ('I was charged twice', 'billing'), ('I dispute this payment', 'billing'), ('Hello', 'other'), ('Do you sell gift cards?', 'other')]
    async def run_evaluation():
        async with lifespan(app):
            client = Client()
            name = 'customer-support-classification-demo'
            if not client.has_dataset(dataset_name=name):
                dataset = client.create_dataset(name)
                client.create_examples(dataset_id=dataset.id, inputs=[{'question': q} for q, c in examples], outputs=[{'category': c} for q, c in examples])
            def target(inputs):
                return {'category': classifier.invoke({"question": inputs["question"]}).category}
            def category_match(outputs, reference_outputs):
                return outputs['category'] == reference_outputs['category']
            evaluate(target, data=name, evaluators=[category_match], experiment_prefix=os.getenv('EXPERIMENT_PREFIX', 'baseline'))
    asyncio.run(run_evaluation())
