# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Streamlit-based conversational AI agent that enables natural language querying of sales data. Users can ask questions in plain English, and the application uses LLM-powered agents to translate those questions into SQL queries, perform analysis, and generate visualizations.

## Running the Application

Install dependencies:
```bash
uv sync
```

Run the Streamlit app:
```bash
uv run streamlit run app.py
```

The application opens at `http://localhost:8501`.

## Architecture

### Agent System Flow

The application implements an **agentic loop** where the LLM orchestrates multiple specialized tools:

1. **User Input** → Agent receives natural language question
2. **Tool Selection** → Agent decides which tool(s) to use
3. **Tool Execution** → One or more tools execute:
   - `lookup_sales_data`: Generates SQL via LLM → queries DuckDB → returns data
   - `analyze_sales_data`: Sends data + question to LLM → returns insights
   - `generate_visualization`: Generates chart config → generates matplotlib code
4. **Iteration** → Agent can chain tools (e.g., lookup → analyze → visualize)
5. **Final Response** → Agent synthesizes results into user-facing answer

### Key Components

**LLM Provider Abstraction** (`app.py:230-241`)
- Supports both OpenAI and Ollama via unified OpenAI client interface
- Ollama uses `base_url` parameter to redirect to local instance
- Provider selection handled in session state

**Dynamic SQL Generation** (`app.py:243-257`)
- Uses LLM to convert natural language → SQL queries
- Prompt engineering includes table schema and column names
- SQL query is cleaned (strips markdown code blocks) before execution

**DuckDB Integration** (`app.py:259-278`)
- Loads parquet file into in-memory DuckDB table on each query
- Executes LLM-generated SQL against the table
- Returns results as pandas DataFrame converted to string

**Visualization Pipeline** (`app.py:360-380`)
- Two-stage process: config generation → code generation
- OpenAI uses structured output (Pydantic model), Ollama uses JSON parsing
- Generated Python code is executed with `exec()` in controlled namespace

**Tool Calling Pattern** (`app.py:446-509`)
- Implements OpenAI-style function calling
- Iterative loop continues until no more tool calls
- Messages list maintains conversation context + tool results

### Session State Management

All configuration stored in `st.session_state`:
- `provider`: "OpenAI" or "Ollama"
- `api_key`: OpenAI API key
- `selected_model`: Current LLM model
- `ollama_url`: Ollama instance URL
- `messages`: Chat history with visualizations

## Data

**Source**: `data/Store_Sales_Price_Elasticity_Promotions_Data.parquet`
- Sales transaction data for stores
- Columns include store IDs, dates, SKUs, prices, promotions
- Loaded into DuckDB for SQL querying

## UI Customization

The application uses custom CSS with brand colors (app.py:19-69):
- Primary purple: `#9333ea`
- Deep purple: `#321b6c`
- Light background: `#f5f0ff`
- Yellow accent: `#f8e4a5`

These match the portfolio site `iampaula.tech` branding.

## Provider-Specific Notes

**OpenAI**:
- Requires API key in sidebar
- Uses `beta.chat.completions.parse()` for structured outputs
- Models: gpt-4o, gpt-4o-mini, gpt-4-turbo, etc.

**Ollama**:
- Requires running Ollama instance (default: `http://localhost:11434`)
- Fetches available models via `/api/tags` endpoint
- Falls back to JSON parsing instead of structured outputs
- Default model: `gpt-oss:20b`

## Important Implementation Details

1. **Visualization Code Execution**: Generated matplotlib code runs in restricted namespace with only `pd` and `plt` available
2. **Error Handling**: Tool failures return error strings that agent can reason about
3. **Prompt Preservation**: User's original prompt passed unchanged to tools (not rephrased by agent)
4. **Stateless Tools**: Each tool call is independent; context maintained only in messages array
