"""
LangGraph-Based RAG Q&A Agent
Builds a minimal Retrieval-Augmented Generation (RAG) agent using LangGraph + LangChain.
"""
import os, glob, shutil
from typing import TypedDict, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Missing OPENAI_API_KEY. Please set it in your environment or .env file.")

docs = []
for path in glob.glob("data/*.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": os.path.basename(path)}))

if not docs:
    raise ValueError("No documents found in data/ directory. Please add .txt files.")

splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = splitter.split_documents(docs)
print(f" Loaded {len(texts)} text chunks from {len(docs)} files.\n")

# ==== Step 2: Create Embeddings ====
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

test_vec = embeddings.embed_query("test")
if not test_vec or len(test_vec) == 0:
    raise RuntimeError("Embedding model failed to produce vectors.")
print(f"Embedding dimension: {len(test_vec)}\n")

# Clean any old vector DB
if os.path.exists("chroma_db"):
    shutil.rmtree("chroma_db")

vectordb = Chroma.from_documents(texts, embeddings, persist_directory="./chroma_db")
print("Vector database successfully created.\n")

class QAState(TypedDict):
    query: str
    context: Optional[str]
    answer: Optional[str]
    reflection: Optional[str]

def plan_node(state: QAState):
    print("PLAN NODE")
    q = state["query"].lower()
    if any(x in q for x in ["what", "how", "why", "explain", "benefit", "advantage"]):
        print("→ Retrieval required.\n")
        return {"next": "retrieve"}
    print("→ Retrieval skipped.\n")
    return {"next": "answer"}


def retrieve_node(state: QAState):
    print("RETRIEVE NODE")
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    results = retriever.invoke(state["query"])

    if isinstance(results, list):
        context = "\n".join([r.page_content for r in results])
        num_docs = len(results)
    else:
        context = results.page_content
        num_docs = 1

    print(f"→ Retrieved {num_docs} relevant chunks.\n")
    return {"context": context}


def answer_node(state: QAState):
    print("ANSWER NODE")
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.3)
    context = state.get("context", "")
    prompt = f"Answer the following question concisely using only the provided context.\n\nContext:\n{context}\n\nQuestion: {state['query']}"
    answer = llm.invoke(prompt).content
    print(f"→ Answer Generated:\n{answer}\n")
    return {"answer": answer}


def reflect_node(state: QAState):
    print("REFLECT NODE")
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    reflection_prompt = f"Question: {state['query']}\nAnswer: {state['answer']}\n\nEvaluate if the answer is relevant and complete. Reply Yes/No and a one-line reason."
    reflection = llm.invoke(reflection_prompt).content
    print(f"→ Reflection Result: {reflection}\n")
    return {"reflection": reflection}

# ==== Step 5: Build LangGraph ====
graph = StateGraph(QAState)
graph.add_node("plan", plan_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("answer", answer_node)
graph.add_node("reflect", reflect_node)

graph.add_edge("plan", "retrieve")
graph.add_edge("retrieve", "answer")
graph.add_edge("answer", "reflect")

graph.set_entry_point("plan")
graph.set_finish_point("reflect")

rag_agent = graph.compile()

# ==== Step 6: Run Agent ====
if __name__ == "__main__":
    query = "What are the benefits of renewable energy?"
    print(f"USER QUERY: {query}\n")
    final_state = rag_agent.invoke({"query": query})
    print("FINAL OUTPUT:")
    print(final_state)
