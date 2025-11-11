# Conversational Sales Intelligence Platform

An AI-powered analytics agent that transforms natural language questions into actionable sales insights with automated visualizations.

**Access here:** https://conversational-sales-intelligence.streamlit.app

## The Problem

Sales teams and analysts need rapid access to data insights but often lack SQL expertise or time to manually create queries and visualizations.

## The Solution

Built an intelligent agent system that bridges the gap between business questions and data analysis by translating natural language into SQL queries, performing automated analysis, and generating visualizations on demand. The platform leverages LLM-powered agents to understand context, query databases, and present insights through an intuitive chat interface.

## Tech Stack

- **Streamlit** - Interactive web application framework
- **OpenAI** - LLM for natural language understanding and agent orchestration
- **DuckDB** - High-performance SQL engine for analytical queries
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Automated data visualization
- **Pydantic** - Data validation and type safety
- **UV** - Modern Python package manager

## Key Features

- **Natural Language Querying** - Ask questions in plain English, no SQL knowledge required
- **Automated Data Analysis** - AI-powered insights from sales data patterns and trends
- **Dynamic Visualizations** - Generates charts and graphs automatically based on query context
- **Real-time Processing** - Instant query execution and response using DuckDB's analytical engine

## Example Capabilities

- "Show me sales for store 1320 on November 1st, 2021"
- "What trends do you see in the November 2021 sales?"
- "Create a graph of sales by store in Nov 2021"
- "Analyze sales by product SKU"

---

## Setup & Installation

Install dependencies using UV:

```bash
uv sync
```

Run the application:

```bash
uv run streamlit run app.py
```

Configure your OpenAI API key in the sidebar when the app opens at `http://localhost:8501`.
