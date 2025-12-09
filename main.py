"""
Tool Registry Pattern for PydanticAI - Minimal Working Example
Instead of registering 100s of tools, expose only 2 tools:
1. tool_search - Find relevant tools
2. tool_invoke - Execute the selected tool
"""

import os
from typing import Any
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.models.openai import OpenAIChatModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json

# ============================================================================
# STEP 1: Tool Registry with Real Functions
# ============================================================================

TOOL_REGISTRY = [
    {
        "id": "get_weather",
        "description": "Get current weather information for a specific city or location",
        "parameters": {"city": "string"},
        "function": lambda city: f"Weather in {city}: 72°F, Sunny with light clouds"
    },
    {
        "id": "calculate_math",
        "description": "Perform mathematical calculations like addition, subtraction, multiplication, division",
        "parameters": {"expression": "string"},
        "function": lambda expression: str(eval(expression))
    },
    {
        "id": "search_database",
        "description": "Search and retrieve customer information from database by name or ID",
        "parameters": {"query": "string"},
        "function": lambda query: f"Database results for '{query}': Found 3 matching records - [Customer #101, #205, #387]"
    },
    {
        "id": "send_email",
        "description": "Send email messages to recipients with subject and body content",
        "parameters": {"to": "string", "subject": "string"},
        "function": lambda to, subject: f"✓ Email sent to {to} with subject: '{subject}'"
    },
    {
        "id": "get_stock_price",
        "description": "Get current stock price and market data for a company ticker symbol",
        "parameters": {"ticker": "string"},
        "function": lambda ticker: f"Stock {ticker}: $142.50 (+2.3% today)"
    }
]

# Pre-compute embeddings for tool descriptions
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
tool_descriptions = [tool["description"] for tool in TOOL_REGISTRY]
tool_embeddings = embedding_model.encode(tool_descriptions)

# ============================================================================
# STEP 2: Setup PydanticAI Agent with Custom Model
# ============================================================================

model = OpenAIChatModel(
    'deepseek-chat',
    provider=DeepSeekProvider(api_key=os.getenv('DEEPSEEK_API_KEY'))
)
agent = Agent(
    model=model,
    system_prompt="""You are a helpful assistant with access to tools via a registry system.

When a user asks a question:
1. First call 'tool_search' with relevant keywords to find available tools
2. Review the returned tools and select the most appropriate one
3. Then call 'tool_invoke' with the tool_id and required arguments

Always search before invoking!"""
)

# ============================================================================
# STEP 3: Expose Only TWO Tools to Agent
# ============================================================================

@agent.tool
def tool_search(ctx: RunContext[Any], query: str) -> str:
    """Search for available tools matching the query.
    
    Args:
        query: Description of what you want to do
        
    Returns:
        JSON list of matching tools with id, description, and parameters
    """
    query_embedding = embedding_model.encode([query])
    similarities = cosine_similarity(query_embedding, tool_embeddings)[0]
    
    # Get top 3 tools above threshold 0.2
    results = []
    for idx, score in enumerate(similarities):
        if score >= 0.2:
            tool = TOOL_REGISTRY[idx]
            results.append({
                "id": tool["id"],
                "description": tool["description"],
                "parameters": tool["parameters"],
                "similarity_score": round(float(score), 3)
            })
    
    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    results = results[:3]
    
    return json.dumps(results, indent=2)

@agent.tool
def tool_invoke(ctx: RunContext[Any], tool_id: str, **kwargs) -> str:
    """Invoke a specific tool by its ID with the given arguments.
    
    Args:
        tool_id: The ID of the tool to invoke (from tool_search results)
        **kwargs: Arguments required by the tool (passed as named parameters)
        
    Returns:
        Result from executing the tool
    """
    # Find the tool in registry
    tool = next((t for t in TOOL_REGISTRY if t["id"] == tool_id), None)
    
    if not tool:
        return f"❌ Error: Tool '{tool_id}' not found in registry"
    
    try:
        # Execute the tool function with unpacked arguments
        result = tool["function"](**kwargs)
        return f"✓ Tool '{tool_id}' executed successfully:\n{result}"
    except Exception as e:
        return f"❌ Error executing '{tool_id}': {str(e)}"

# ============================================================================
# STEP 4: Demo Usage
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Tool Registry Pattern Demo - Only 2 Tools Registered!")
    print("=" * 70)
    
    queries = [
        "What's the weather in San Francisco?",
        "Calculate 156 * 23 + 500",
        "Find customer information for Jane Doe",
        "What's the stock price of AAPL?"
    ]
    
    for query in queries:
        print(f"\n{'─' * 70}")
        print(f"📝 Query: {query}")
        print(f"{'─' * 70}")
        
        result = agent.run_sync(user_prompt=query)
        print(f"🤖 Response: {result.output}\n")