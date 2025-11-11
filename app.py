import streamlit as st
from openai import OpenAI
import pandas as pd
import json
import duckdb
from pydantic import BaseModel, Field
import os
import matplotlib.pyplot as plt
import requests

# Page config
st.set_page_config(
    page_title="AI Sales Data Agent",
    page_icon="📊",
    layout="wide"
)

# Custom CSS with brand colors
st.markdown("""
<style>
    /* Main brand colors from iampaula.tech */
    :root {
        --primary-purple: #9333ea;
        --primary-purple-light: #7b3ff2;
        --light-purple-bg: #f5f0ff;
        --deep-purple: #321b6c;
        --yellow-accent: #f8e4a5;
        --dark-text: #1d1d1d;
    }

    /* Header styling */
    .main h1 {
        color: var(--deep-purple) !important;
        font-weight: 700;
    }

    /* Sidebar header */
    [data-testid="stSidebar"] h2 {
        color: var(--deep-purple) !important;
    }

    /* Button hover effects */
    .stButton > button:hover {
        background-color: var(--primary-purple-light) !important;
        border-color: var(--primary-purple-light) !important;
    }

    /* Status widget styling */
    .stStatus {
        background-color: var(--light-purple-bg) !important;
    }

    /* Warning/Info boxes with yellow accent */
    .stAlert {
        border-left: 4px solid var(--primary-purple) !important;
    }

    /* Chat message styling */
    [data-testid="stChatMessage"] {
        background-color: var(--light-purple-bg) !important;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: var(--light-purple-bg) !important;
        color: var(--deep-purple) !important;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("📊 AI Sales Data Agent")
st.markdown("Ask questions about Store Sales Price Elasticity Promotions data")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'api_key' not in st.session_state:
    st.session_state.api_key = ""
if 'provider' not in st.session_state:
    st.session_state.provider = "OpenAI"
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = None
if 'ollama_url' not in st.session_state:
    st.session_state.ollama_url = "http://localhost:11434"

# Constants
TRANSACTION_DATA_FILE_PATH = 'data/Store_Sales_Price_Elasticity_Promotions_Data.parquet'
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "gpt-oss:20b"


def get_ollama_models():
    """Get available models from Ollama"""
    try:
        response = requests.get(f"{st.session_state.ollama_url}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            return [model['name'] for model in models]
        return []
    except Exception as e:
        st.sidebar.error(f"Could not connect to Ollama: {str(e)}")
        return []


def get_openai_models():
    """Get available OpenAI models"""
    # Common OpenAI models - we can't easily fetch this without making an API call
    return [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "gpt-4",
        "gpt-3.5-turbo"
    ]


# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")

    # Provider selection
    provider = st.selectbox(
        "Provider",
        ["OpenAI", "Ollama"],
        index=0 if st.session_state.provider == "OpenAI" else 1,
        help="Choose between OpenAI or Ollama"
    )
    st.session_state.provider = provider

    # API Key or Ollama URL based on provider
    if provider == "OpenAI":
        api_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.api_key,
            help="Enter your OpenAI API key"
        )
        if api_key_input:
            st.session_state.api_key = api_key_input

        # Model selection for OpenAI
        available_models = get_openai_models()
        if st.session_state.selected_model not in available_models:
            st.session_state.selected_model = DEFAULT_OPENAI_MODEL

        selected_model = st.selectbox(
            "Model",
            available_models,
            index=available_models.index(st.session_state.selected_model) if st.session_state.selected_model in available_models else 0,
            help="Select the OpenAI model to use"
        )
        st.session_state.selected_model = selected_model

    else:  # Ollama
        ollama_url = st.text_input(
            "Ollama URL",
            value=st.session_state.ollama_url,
            help="URL of your Ollama instance"
        )
        st.session_state.ollama_url = ollama_url

        # Get available Ollama models
        available_models = get_ollama_models()

        if available_models:
            # Set default if not already set or if current selection not in list
            if st.session_state.selected_model not in available_models:
                if DEFAULT_OLLAMA_MODEL in available_models:
                    st.session_state.selected_model = DEFAULT_OLLAMA_MODEL
                else:
                    st.session_state.selected_model = available_models[0]

            selected_model = st.selectbox(
                "Model",
                available_models,
                index=available_models.index(st.session_state.selected_model) if st.session_state.selected_model in available_models else 0,
                help="Select the Ollama model to use"
            )
            st.session_state.selected_model = selected_model
        else:
            st.warning("No Ollama models found. Make sure Ollama is running.")
            st.session_state.selected_model = DEFAULT_OLLAMA_MODEL

    st.markdown("---")
    st.markdown("### Example Queries")
    st.markdown("""
    - Show me sales for store 1320 on November 1st, 2021
    - What trends do you see in the November 2021 sales?
    - Create a graph of sales by store in Nov 2021
    - Analyze sales by product SKU
    """)

# SQL Generation Prompt
SQL_GENERATION_PROMPT = """
Generate an SQL query based on a prompt. Do not reply with anything besides the SQL query.
The prompt is: {prompt}

The available columns are: {columns}
The table name is: {table_name}
"""

# Data Analysis Prompt
DATA_ANALYSIS_PROMPT = """
Analyze the following data: {data}
Your job is to answer the following question: {prompt}
"""

# Chart Configuration Prompt
CHART_CONFIGURATION_PROMPT = """
Generate a chart configuration based on this data: {data}
The goal is to show: {visualization_goal}
"""

# Create Chart Prompt
CREATE_CHART_PROMPT = """
Write python code to create a chart based on the following configuration.
Only return the code, no other text.
config: {config}
"""

# Visualization Config Model
class VisualizationConfig(BaseModel):
    chart_type: str = Field(..., description="Type of chart to generate")
    x_axis: str = Field(..., description="Name of the x-axis column")
    y_axis: str = Field(..., description="Name of the y-axis column")
    title: str = Field(..., description="Title of the chart")


def get_client():
    """Get LLM client based on selected provider"""
    if st.session_state.provider == "OpenAI":
        if not st.session_state.api_key:
            return None
        return OpenAI(api_key=st.session_state.api_key)
    else:  # Ollama
        return OpenAI(
            base_url=f"{st.session_state.ollama_url}/v1",
            api_key="ollama"  # Ollama doesn't need a real API key
        )


def generate_sql_query(prompt: str, columns: list, table_name: str, client: OpenAI) -> str:
    """Generate an SQL query based on a prompt"""
    formatted_prompt = SQL_GENERATION_PROMPT.format(
        prompt=prompt,
        columns=columns,
        table_name=table_name
    )

    response = client.chat.completions.create(
        model=st.session_state.selected_model,
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    return response.choices[0].message.content


def lookup_sales_data(prompt: str, client: OpenAI) -> str:
    """Implementation of sales data lookup from parquet file using SQL"""
    try:
        table_name = "sales"

        # Read the parquet file into a DuckDB table
        df = pd.read_parquet(TRANSACTION_DATA_FILE_PATH)
        duckdb.sql(f"CREATE TABLE IF NOT EXISTS {table_name} AS SELECT * FROM df")

        # Generate the SQL code
        sql_query = generate_sql_query(prompt, df.columns, table_name, client)
        sql_query = sql_query.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "")

        # Execute the SQL query
        result = duckdb.sql(sql_query).df()

        return result.to_string()
    except Exception as e:
        return f"Error accessing data: {str(e)}"


def analyze_sales_data(prompt: str, data: str, client: OpenAI) -> str:
    """Implementation of AI-powered sales data analysis"""
    formatted_prompt = DATA_ANALYSIS_PROMPT.format(data=data, prompt=prompt)

    response = client.chat.completions.create(
        model=st.session_state.selected_model,
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    analysis = response.choices[0].message.content
    return analysis if analysis else "No analysis could be generated"


def extract_chart_config(data: str, visualization_goal: str, client: OpenAI) -> dict:
    """Generate chart visualization configuration"""
    formatted_prompt = CHART_CONFIGURATION_PROMPT.format(
        data=data,
        visualization_goal=visualization_goal
    )

    # For Ollama, use regular completion without structured output
    if st.session_state.provider == "Ollama":
        enhanced_prompt = formatted_prompt + "\n\nProvide your response as a JSON object with these fields: chart_type, x_axis, y_axis, title"
        response = client.chat.completions.create(
            model=st.session_state.selected_model,
            messages=[{"role": "user", "content": enhanced_prompt}],
        )
        try:
            content = response.choices[0].message.content
            # Try to parse JSON from response
            content = content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            config = json.loads(content)
            return {
                "chart_type": config.get("chart_type", "line"),
                "x_axis": config.get("x_axis", "date"),
                "y_axis": config.get("y_axis", "value"),
                "title": config.get("title", visualization_goal),
                "data": data
            }
        except Exception:
            return {
                "chart_type": "line",
                "x_axis": "date",
                "y_axis": "value",
                "title": visualization_goal,
                "data": data
            }
    else:
        # For OpenAI, use structured output
        response = client.beta.chat.completions.parse(
            model=st.session_state.selected_model,
            messages=[{"role": "user", "content": formatted_prompt}],
            response_format=VisualizationConfig,
        )

        try:
            content = response.choices[0].message.parsed

            return {
                "chart_type": content.chart_type,
                "x_axis": content.x_axis,
                "y_axis": content.y_axis,
                "title": content.title,
                "data": data
            }
        except Exception:
            return {
                "chart_type": "line",
                "x_axis": "date",
                "y_axis": "value",
                "title": visualization_goal,
                "data": data
            }


def create_chart(config: dict, client: OpenAI) -> str:
    """Create a chart based on the configuration"""
    formatted_prompt = CREATE_CHART_PROMPT.format(config=config)

    response = client.chat.completions.create(
        model=st.session_state.selected_model,
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    code = response.choices[0].message.content
    code = code.replace("```python", "").replace("```", "")
    code = code.strip()

    return code


def generate_visualization(data: str, visualization_goal: str, client: OpenAI) -> str:
    """Generate a visualization based on the data and goal"""
    config = extract_chart_config(data, visualization_goal, client)
    code = create_chart(config, client)
    return code


# Tool implementations wrapper for agent
def get_tool_implementations(client: OpenAI):
    """Get tool implementations with client injected"""
    return {
        "lookup_sales_data": lambda prompt: lookup_sales_data(prompt, client),
        "analyze_sales_data": lambda prompt, data: analyze_sales_data(prompt, data, client),
        "generate_visualization": lambda data, visualization_goal: generate_visualization(data, visualization_goal, client)
    }


# Define tools schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_sales_data",
            "description": "Look up data from Store Sales Price Elasticity Promotions dataset",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "The unchanged prompt that the user provided."}
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_sales_data",
            "description": "Analyze sales data to extract insights",
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {"type": "string", "description": "The lookup_sales_data tool's output."},
                    "prompt": {"type": "string", "description": "The unchanged prompt that the user provided."}
                },
                "required": ["data", "prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_visualization",
            "description": "Generate Python code to create data visualizations",
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {"type": "string", "description": "The lookup_sales_data tool's output."},
                    "visualization_goal": {"type": "string", "description": "The goal of the visualization."}
                },
                "required": ["data", "visualization_goal"]
            }
        }
    }
]

SYSTEM_PROMPT = """
You are a helpful assistant that can answer questions about the Store Sales Price Elasticity Promotions dataset.
"""


def handle_tool_calls(tool_calls, messages, tool_implementations):
    """Execute tool calls and append results to messages"""
    for tool_call in tool_calls:
        function = tool_implementations[tool_call.function.name]
        function_args = json.loads(tool_call.function.arguments)
        result = function(**function_args)
        messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})

    return messages


def run_agent(user_input: str, client: OpenAI):
    """Run the agent with the user input"""
    messages = [{"role": "user", "content": user_input}]

    # Add system prompt
    system_prompt = {"role": "system", "content": SYSTEM_PROMPT}
    messages.append(system_prompt)

    tool_implementations = get_tool_implementations(client)

    # Track visualizations
    visualizations = []

    with st.status("Agent is thinking...", expanded=True) as status:
        iteration = 0
        while True:
            iteration += 1
            provider_name = st.session_state.provider
            st.write(f"Iteration {iteration}: Calling {provider_name}...")

            response = client.chat.completions.create(
                model=st.session_state.selected_model,
                messages=messages,
                tools=tools,
            )

            messages.append(response.choices[0].message)
            tool_calls = response.choices[0].message.tool_calls

            if tool_calls:
                st.write(f"Executing {len(tool_calls)} tool call(s)...")
                for tool_call in tool_calls:
                    st.write(f"- {tool_call.function.name}")

                    # Check if it's a visualization call
                    if tool_call.function.name == "generate_visualization":
                        function = tool_implementations[tool_call.function.name]
                        function_args = json.loads(tool_call.function.arguments)
                        viz_code = function(**function_args)
                        visualizations.append(viz_code)
                        messages.append({"role": "tool", "content": viz_code, "tool_call_id": tool_call.id})
                    else:
                        function = tool_implementations[tool_call.function.name]
                        function_args = json.loads(tool_call.function.arguments)
                        result = function(**function_args)
                        messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
            else:
                st.write("Agent finished processing")
                status.update(label="Agent completed!", state="complete")
                break

    final_response = response.choices[0].message.content
    return final_response, visualizations


# Main chat interface
if st.session_state.provider == "OpenAI" and not st.session_state.api_key:
    st.warning("Please enter your OpenAI API key in the sidebar to get started.")
elif st.session_state.provider == "Ollama" and not st.session_state.selected_model:
    st.warning("Please make sure Ollama is running and has models available.")
else:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "visualizations" in message and message["visualizations"]:
                for viz_code in message["visualizations"]:
                    st.code(viz_code, language="python")
                    try:
                        # Execute visualization code
                        exec_globals = {"pd": pd, "plt": plt}
                        exec(viz_code, exec_globals)
                        st.pyplot(plt.gcf())
                        plt.clf()
                    except Exception as e:
                        st.error(f"Error executing visualization: {str(e)}")

    # Chat input
    if user_input := st.chat_input("Ask a question about the sales data..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        # Get agent response
        with st.chat_message("assistant"):
            client = get_client()
            try:
                response, visualizations = run_agent(user_input, client)
                st.markdown(response)

                # Display visualizations
                if visualizations:
                    st.subheader("Visualizations")
                    for viz_code in visualizations:
                        with st.expander("View Code"):
                            st.code(viz_code, language="python")

                        try:
                            # Execute visualization code
                            exec_globals = {"pd": pd, "plt": plt}
                            exec(viz_code, exec_globals)
                            st.pyplot(plt.gcf())
                            plt.clf()
                        except Exception as e:
                            st.error(f"Error executing visualization: {str(e)}")

                # Add assistant message to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "visualizations": visualizations
                })
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Sorry, I encountered an error: {str(e)}"
                })

# Add clear chat button in sidebar
with st.sidebar:
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
