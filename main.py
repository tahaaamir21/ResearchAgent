
import os
import uuid
from typing import List, Dict, TypedDict, Annotated
from dotenv import load_dotenv
import arxiv
import serpapi

# LangChain & LangGraph imports
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END

# Memory (ChromaDB) imports
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Load environment variables
load_dotenv()

# Groq chat model used by all LLM nodes
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# ============================================================================
# PART 1: STATE DEFINITION
# ============================================================================

class ResearchState(TypedDict):
    """State that flows through the graph"""
    query: str                          # User's research question
    raw_sources: List[Dict]             # All search results
    relevant_sources: List[Dict]        # Filtered quality sources
    summaries: List[Dict]               # Key points from each source
    final_report: str                   # Final synthesized report
    search_iterations: int              # Track search attempts
    error: str                          # Error messages if any
    memory_hits: List[Dict]             # Retrieved items from memory


# ============================================================================
# PART 2: MEMORY (ChromaDB)
# ============================================================================

# Initialize persistent vector memory
_MEMORY_DIR = "memory_db"

_embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

_chroma_client = chromadb.PersistentClient(path=_MEMORY_DIR, settings=Settings(allow_reset=False))
_memory_collection = _chroma_client.get_or_create_collection(
    name="research_memory",
    embedding_function=_embedding_fn,
)

def memory_search(query: str, n_results: int = 3) -> List[Dict]:
    """Retrieve semantically similar past reports/snippets from memory."""
    try:
        q = _memory_collection.query(query_texts=[query], n_results=n_results)
        results: List[Dict] = []
        ids = q.get("ids", [[]])[0]
        docs = q.get("documents", [[]])[0]
        metas = q.get("metadatas", [[]])[0]
        for i in range(len(ids)):
            meta = metas[i] or {}
            results.append({
                "title": meta.get("title", f"Memory Item {i+1}"),
                "url": meta.get("url", ""),
                "summary": (docs[i] or "")[:500],
                "source_type": "memory"
            })
        if results:
            print(f"✓ Retrieved {len(results)} memory items")
        return results
    except Exception as e:
        print(f"⚠ Memory search failed: {e}")
        return []

def memory_save(query: str, report: str, sources: List[Dict]) -> None:
    """Persist the final report and minimal source metadata for future recall."""
    try:
        doc_id = str(uuid.uuid4())
        # Concise metadata to aid future filtering
        meta = {
            "query": query,
            "title": f"Report: {query[:60]}",
            "num_sources": len(sources),
        }
        _memory_collection.add(ids=[doc_id], documents=[report], metadatas=[meta])
        print("✓ Saved report to memory")
    except Exception as e:
        print(f"⚠ Memory save failed: {e}")


# ============================================================================
# PART 3: SEARCH TOOLS
# ============================================================================

def search_arxiv(query: str, max_results: int = 5) -> List[Dict]:
    """Search arXiv for academic papers"""
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        
        results = []
        for paper in search.results():
            results.append({
                "title": paper.title,
                "authors": ", ".join([a.name for a in paper.authors[:3]]),  # First 3 authors
                "summary": paper.summary[:500],  # Truncate for token efficiency
                "url": paper.pdf_url,
                "published": paper.published.strftime("%Y-%m-%d"),
                "source_type": "arxiv"
            })
        
        print(f"✓ Found {len(results)} arXiv papers")
        return results
    
    except Exception as e:
        print(f"✗ arXiv search failed: {e}")
        return []


def search_web(query: str, num_results: int = 5) -> List[Dict]:
    """Search web using SerpAPI"""
    try:
        api_key = os.getenv("SERPAPI_KEY")
        if not api_key:
            print("⚠ SERPAPI_KEY not found, skipping web search")
            return []
        
        # Use the correct serpapi API
        results_dict = serpapi.search({
            "q": query,
            "api_key": api_key,
            "num": num_results,
            "engine": "google"
        })
        
        organic_results = results_dict.get("organic_results", [])
        
        results = []
        for r in organic_results:
            results.append({
                "title": r.get("title", "No title"),
                "url": r.get("link", ""),
                "summary": r.get("snippet", "")[:500],
                "source_type": "web"
            })
        
        print(f"✓ Found {len(results)} web results")
        return results
    
    except Exception as e:
        print(f"✗ Web search failed: {e}")
        return []


# ============================================================================
# PART 3: GRAPH NODES (The actual AI logic)
# ============================================================================

def search_node(state: ResearchState) -> ResearchState:
    """Node 1: Search for information from multiple sources"""
    print("\n🔍 SEARCHING FOR SOURCES...")
    
    query = state["query"]
    
    # First: recall from memory
    memory_results = memory_search(query, n_results=3)

    # Then: search both arXiv and web
    arxiv_results = search_arxiv(query, max_results=5)
    web_results = search_web(query, num_results=5)
    
    # Combine all sources
    all_sources = memory_results + arxiv_results + web_results
    
    if not all_sources:
        return {
            **state,
            "raw_sources": [],
            "error": "No sources found. Try a different query."
        }
    
    print(f"✓ Total sources found: {len(all_sources)}")
    
    return {
        **state,
        "raw_sources": all_sources,
        "search_iterations": state.get("search_iterations", 0) + 1,
        "error": "",
        "memory_hits": memory_results
    }


def filter_node(state: ResearchState) -> ResearchState:
    """Node 2: Filter sources for relevance using Groq LLM"""
    print("\n🎯 FILTERING FOR RELEVANCE...")
    
    if not state["raw_sources"]:
        return {**state, "relevant_sources": []}
    
    # Initialize Groq LLM
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    relevant = []
    
    for idx, source in enumerate(state["raw_sources"][:10], 1):  # Limit to 10 for speed
        try:
            # Create prompt for relevance check
            prompt = f"""You are a research assistant. Determine if this source is relevant to the query.

Query: {state['query']}

Source Information:
Title: {source['title']}
Summary: {source['summary']}

Answer with ONLY 'YES' if highly relevant, or 'NO' if not relevant. Be strict."""
            
            response = llm.invoke(prompt)
            answer = response.content.strip().upper()
            
            if "YES" in answer:
                relevant.append(source)
                print(f"  ✓ Source {idx}: Relevant - {source['title'][:60]}...")
            else:
                print(f"  ✗ Source {idx}: Not relevant")
        
        except Exception as e:
            print(f"  ⚠ Error checking source {idx}: {e}")
            # Include it anyway if filtering fails
            relevant.append(source)
    
    print(f"\n✓ Filtered to {len(relevant)} relevant sources")
    
    return {
        **state,
        "relevant_sources": relevant
    }


def summarize_node(state: ResearchState) -> ResearchState:
    """Node 3: Extract key findings from each relevant source"""
    print("\n📝 EXTRACTING KEY FINDINGS...")
    
    if not state["relevant_sources"]:
        return {**state, "summaries": []}
    
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    summaries = []
    
    for idx, source in enumerate(state["relevant_sources"], 1):
        try:
            prompt = f"""Extract the 3-5 most important findings or key points from this source.

Title: {source['title']}
Content: {source['summary']}

Provide ONLY a bullet-point list of key findings. Be concise and factual."""
            
            response = llm.invoke(prompt)
            
            summaries.append({
                "source_title": source['title'],
                "source_url": source.get('url', 'N/A'),
                "source_type": source.get('source_type', 'unknown'),
                "key_points": response.content
            })
            
            print(f"  ✓ Summarized source {idx}/{len(state['relevant_sources'])}")
        
        except Exception as e:
            print(f"  ✗ Failed to summarize source {idx}: {e}")
    
    print(f"✓ Created {len(summaries)} summaries")
    
    return {
        **state,
        "summaries": summaries
    }


def synthesize_node(state: ResearchState) -> ResearchState:
    """Node 4: Create comprehensive final report"""
    print("\n📊 SYNTHESIZING FINAL REPORT...")
    
    if not state["summaries"]:
        return {
            **state,
            "final_report": "No information could be synthesized. Please try a different query."
        }
    
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.3,  # Slightly higher for better synthesis
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Combine all summaries into context
    combined_findings = "\n\n".join([
        f"Source {idx}: {s['source_title']}\n{s['key_points']}"
        for idx, s in enumerate(state['summaries'], 1)
    ])
    
    # Create synthesis prompt
    prompt = f"""You are a research analyst. Create a comprehensive research report based on these sources.

RESEARCH QUESTION: {state['query']}

SOURCES AND FINDINGS:
{combined_findings}

Create a well-structured report with:
1. **Executive Summary** (2-3 sentences)
2. **Key Findings** (synthesize main points across all sources)
3. **Important Details** (noteworthy specifics)
4. **Conclusion** (what this means overall)

Be analytical. Highlight consensus and contradictions. Write in clear, professional language."""
    
    try:
        response = llm.invoke(prompt)
        final_report = response.content
        
        # Add source citations
        sources_section = "\n\n---\n\n## Sources Referenced:\n\n"
        for idx, s in enumerate(state['summaries'], 1):
            sources_section += f"{idx}. [{s['source_title']}]({s['source_url']}) ({s['source_type']})\n"
        
        final_report += sources_section
        
        print("✓ Report synthesized successfully")
        # Persist to memory for future recall
        try:
            memory_save(state['query'], final_report, state.get('relevant_sources', []))
        except Exception as e:
            print(f"⚠ Failed to persist report to memory: {e}")
        
        return {
            **state,
            "final_report": final_report
        }
    
    except Exception as e:
        print(f"✗ Synthesis failed: {e}")
        return {
            **state,
            "final_report": f"Error creating final report: {e}"
        }


# ============================================================================
# PART 4: CONDITIONAL LOGIC
# ============================================================================

def should_continue_searching(state: ResearchState) -> str:
    """Decide if we need to search again or proceed to summarization"""
    
    # Check if we have enough sources
    num_sources = len(state.get("relevant_sources", []))
    iterations = state.get("search_iterations", 0)
    
    # If we have < 3 sources and haven't tried 3 times, search again
    if num_sources < 3 and iterations < 3:
        print(f"⚠ Only {num_sources} sources found. Searching again...")
        return "search"
    
    # Otherwise, proceed to summarization
    return "summarize"


# ============================================================================
# PART 5: BUILD THE GRAPH
# ============================================================================

def create_research_graph():
    """Construct the LangGraph workflow"""
    
    # Initialize the graph
    workflow = StateGraph(ResearchState)
    
    # Add all nodes
    workflow.add_node("search", search_node)
    workflow.add_node("filter", filter_node)
    workflow.add_node("summarize", summarize_node)
    workflow.add_node("synthesize", synthesize_node)
    
    # Define the flow
    workflow.set_entry_point("search")
    
    # search -> filter (always)
    workflow.add_edge("search", "filter")
    
    # filter -> conditional (search again OR summarize)
    workflow.add_conditional_edges(
        "filter",
        should_continue_searching,
        {
            "search": "search",      # Loop back if needed
            "summarize": "summarize"  # Proceed if we have enough
        }
    )
    
    # summarize -> synthesize -> END
    workflow.add_edge("summarize", "synthesize")
    workflow.add_edge("synthesize", END)
    
    # Compile the graph
    return workflow.compile()


# ============================================================================
# PART 6: MAIN EXECUTION
# ============================================================================

def run_research_agent(query: str) -> str:
    """Main function to run the research agent"""
    
    print("="*70)
    print("🤖 RESEARCH AGENT STARTING")
    print("="*70)
    print(f"Query: {query}\n")
    
    # Check for API keys
    if not os.getenv("GROQ_API_KEY"):
        return "❌ ERROR: GROQ_API_KEY not found in environment variables"
    
    # Create the graph
    app = create_research_graph()
    
    # Initial state
    initial_state = {
        "query": query,
        "raw_sources": [],
        "relevant_sources": [],
        "summaries": [],
        "final_report": "",
        "search_iterations": 0,
        "error": ""
    }
    
    try:
        # Run the graph
        final_state = app.invoke(initial_state)
        
        # Check for errors
        if final_state.get("error"):
            return f"❌ Error: {final_state['error']}"
        
        print("\n" + "="*70)
        print("✅ RESEARCH COMPLETE")
        print("="*70)
        
        return final_state["final_report"]
    
    except Exception as e:
        return f"❌ Agent execution failed: {str(e)}"


# ============================================================================
# PART 7: EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example research questions
    queries = [
        "What are the latest findings on quantum computing noise reduction techniques?",
        "What are the recent advances in large language model efficiency?",
        "What is the current state of research on CRISPR gene editing safety?"
    ]
    
    # Run research on the first query
    query = queries[0]
    
    report = run_research_agent(query)
    
    print("\n" + "="*70)
    print("📄 FINAL REPORT")
    print("="*70)
    print(report)
    
    # Optional: Save report to file
    with open("research_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Research Query: {query}\n\n")
        f.write(report)
    
    print("\n✓ Report saved to research_report.txt")