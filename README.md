# ai-agent-tool-scaling

A minimal working example demonstrating the Tool Registry Pattern using PydanticAI.  
Instead of registering many tools, only two meta-tools are exposed:
- `tool_search`: Find relevant tools based on a query.
- `tool_invoke`: Execute a selected tool with arguments.

## Setup

1. **Clone the repository**  
   ```
   git clone <repo-url>
   cd ai-agent-tool-scaling
   ```

2. **Create and activate a virtual environment**  
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**  
   ```
   pip install -r requirements.txt
   ```

4. **Set your DeepSeek API key**  
   ```
   export DEEPSEEK_API_KEY=your_api_key_here
   ```

## Running the Code

```
python main.py
```

## Main Sections

- **Tool Registry**:  
  A list of real tool functions with descriptions and parameters.

- **Embeddings & Search**:  
  Uses sentence-transformers to embed tool descriptions and perform similarity search.

- **PydanticAI Agent**:  
  Configured with a system prompt and only two tools: `tool_search` and `tool_invoke`.

- **Demo Usage**:  
  Example queries are run to show how the agent searches for and invokes tools.

```