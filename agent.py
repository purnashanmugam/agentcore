import argparse
import asyncio
import json
import logging
import math
import operator
import os
from typing import List

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_mcp_adapters.client import MultiServerMCPClient

app = BedrockAgentCoreApp()
logger = logging.getLogger(__name__)

DEFAULT_GATEWAY_URL = (
    "https://gateway-quick-start-a162dd-57gbp7wj9o.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
)
GATEWAY_SERVER_NAME = "agentcore_gateway"
GATEWAY_URL = os.environ.get("AGENTCORE_MCP_GATEWAY_URL", DEFAULT_GATEWAY_URL)
GATEWAY_BEARER_TOKEN = os.environ.get("AGENTCORE_MCP_GATEWAY_TOKEN")


def _run_async(coro):
    """Safely run async code from sync context."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _build_gateway_connection():
    """Build connection payload for the AgentCore MCP gateway."""
    if not GATEWAY_URL:
        return None

    headers = {"Content-Type": "application/json"}
    if GATEWAY_BEARER_TOKEN:
        token = GATEWAY_BEARER_TOKEN.strip()
        if token and not token.lower().startswith("bearer "):
            token = f"Bearer {token}"
        headers["Authorization"] = token

    return {
        "transport": "streamable_http",
        "url": GATEWAY_URL,
        "headers": headers,
    }


def _load_gateway_tools() -> List[BaseTool]:
    """Discover MCP tools that sit behind the AgentCore gateway."""
    connection = _build_gateway_connection()
    if not connection:
        logger.info("AgentCore gateway URL not provided; skipping MCP tool discovery.")
        return []

    client = MultiServerMCPClient(
        {GATEWAY_SERVER_NAME: connection},
        tool_name_prefix=True,
    )

    try:
        tools = _run_async(client.get_tools(server_name=GATEWAY_SERVER_NAME))
        if tools:
            logger.info(
                "Loaded %s tools from AgentCore gateway: %s",
                len(tools),
                ", ".join(tool.name for tool in tools),
            )
        else:
            logger.warning("AgentCore gateway responded without any tools.")
        return tools
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unable to load MCP tools from AgentCore gateway: %s", exc)
        return []


GATEWAY_TOOLS: List[BaseTool] = _load_gateway_tools()


# Create calculator tool
@tool
def calculator(expression: str) -> str:
    """
    Calculate the result of a mathematical expression.
    
    Args:
        expression: A mathematical expression as a string (e.g., "2 + 3 * 4", "sqrt(16)", "sin(pi/2)")
    
    Returns:
        The result of the calculation as a string
    """
    try:
        # Define safe functions that can be used in expressions
        safe_dict = {
            "__builtins__": {},
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow,
            # Math functions
            "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "log": math.log, "log10": math.log10, "exp": math.exp,
            "pi": math.pi, "e": math.e,
            "ceil": math.ceil, "floor": math.floor,
            "degrees": math.degrees, "radians": math.radians,
            # Basic operators (for explicit use)
            "add": operator.add, "sub": operator.sub,
            "mul": operator.mul, "truediv": operator.truediv,
        }
        
        # Evaluate the expression safely
        result = eval(expression, safe_dict)
        return str(result)
        
    except ZeroDivisionError:
        return "Error: Division by zero"
    except ValueError as e:
        return f"Error: Invalid value - {str(e)}"
    except SyntaxError:
        return "Error: Invalid mathematical expression"
    except Exception as e:
        return f"Error: {str(e)}"

# Create a custom weather tool
@tool
def weather():
    """Get weather"""  # Dummy implementation
    return "sunny"


@tool
def list_gateway_tools() -> str:
    """List the MCP tools available behind the AgentCore gateway."""
    if not GATEWAY_URL:
        return (
            "The AgentCore MCP gateway URL is not configured. "
            "Set the AGENTCORE_MCP_GATEWAY_URL env var to enable discovery."
        )

    if not GATEWAY_TOOLS:
        return (
            "No MCP tools are currently reachable via the AgentCore gateway. "
            "Verify the gateway URL or provide credentials if required."
        )

    lines = [
        f"- {tool.name}: {getattr(tool, 'description', 'No description available')}"
        for tool in GATEWAY_TOOLS
    ]
    return "Discovered AgentCore gateway tools:\n" + "\n".join(lines)

# Define the agent using manual LangGraph construction
def create_agent():
    """Create and configure the LangGraph agent"""
    from langchain_aws import ChatBedrock
    
    # Initialize your LLM (adjust model and parameters as needed)
    llm = ChatBedrock(
        model_id="global.anthropic.claude-haiku-4-5-20251001-v1:0",  # or your preferred model
        model_kwargs={"temperature": 0.1}
    )
    
    # Bind tools to the LLM
    tools = [calculator, weather, list_gateway_tools]
    if GATEWAY_TOOLS:
        tools.extend(GATEWAY_TOOLS)
    llm_with_tools = llm.bind_tools(tools)
    
    # System message
    if GATEWAY_TOOLS:
        gateway_tool_names = ", ".join(tool.name for tool in GATEWAY_TOOLS)
        gateway_instruction = (
            "You can call the AgentCore gateway MCP tools when needed. "
            f"Current gateway tool handles: {gateway_tool_names}. "
            "Call list_gateway_tools first if you need more context."
        )
    else:
        gateway_instruction = (
            "AgentCore gateway tools are currently unavailable; rely on local tools instead."
        )
    system_message = (
        "You're a helpful assistant. You can do simple math calculation, and tell the weather. "
        + gateway_instruction
    )
    
    # Define the chatbot node
    def chatbot(state: MessagesState):
        # Add system message if not already present
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_message)] + messages
        
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    # Create the graph
    graph_builder = StateGraph(MessagesState)
    
    # Add nodes
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", ToolNode(tools))
    
    # Add edges
    graph_builder.add_conditional_edges(
        "chatbot",
        tools_condition,
    )
    graph_builder.add_edge("tools", "chatbot")
    
    # Set entry point
    graph_builder.set_entry_point("chatbot")
    
    # Compile the graph
    return graph_builder.compile()

# Initialize the agent
agent = create_agent()

@app.entrypoint
def langgraph_bedrock(payload):
    """
    Invoke the agent with a payload
    """
    user_input = payload.get("prompt")
    
    # Create the input in the format expected by LangGraph
    response = agent.invoke({"messages": [HumanMessage(content=user_input)]})
    
    # Extract the final message content
    return response["messages"][-1].content

if __name__ == "__main__":
    app.run()
