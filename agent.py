import argparse
import asyncio
import json
import logging
import math
import operator
import os
from typing import List, Optional

import boto3
import httpx
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore_starter_toolkit.operations.gateway import GatewayClient
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.exceptions import NoCredentialsError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

app = BedrockAgentCoreApp()
logger = logging.getLogger(__name__)

DEFAULT_GATEWAY_URL = (
    "https://gateway-quick-start-a162dd-57gbp7wj9o.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
)
GATEWAY_SERVER_NAME = "agentcore_gateway"
GATEWAY_REGION = os.environ.get("AGENTCORE_MCP_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
GATEWAY_ID = os.environ.get("AGENTCORE_MCP_GATEWAY_ID")
CONFIGURED_GATEWAY_URL = os.environ.get("AGENTCORE_MCP_GATEWAY_URL")
GATEWAY_AUTH_MODE = os.environ.get("AGENTCORE_MCP_AUTH_MODE", "IAM").upper()
SIGV4_SERVICE_NAME = os.environ.get("AGENTCORE_MCP_SIGV4_SERVICE", "bedrock-agentcore")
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


def _resolve_gateway_url() -> Optional[str]:
    """Resolve the gateway URL via env overrides or GatewayClient lookup."""
    if CONFIGURED_GATEWAY_URL:
        return CONFIGURED_GATEWAY_URL

    if GATEWAY_ID:
        try:
            gateway_client = GatewayClient(region_name=GATEWAY_REGION)
            gateway = gateway_client.client.get_gateway(gatewayIdentifier=GATEWAY_ID)
            url = gateway.get("gatewayUrl")
            if url:
                logger.info("Resolved gateway URL from GatewayClient for %s", GATEWAY_ID)
                return url
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to resolve gateway URL from GatewayClient: %s", exc)
            return None

    return DEFAULT_GATEWAY_URL


GATEWAY_URL = _resolve_gateway_url()


class SigV4HTTPXAuth(httpx.Auth):
    """httpx.Auth adapter that applies AWS SigV4 signing."""

    def __init__(
        self,
        service_name: str,
        region_name: str,
        session: Optional[boto3.Session] = None,
    ):
        self.service_name = service_name
        self.region_name = region_name
        self.session = session or boto3.Session(region_name=region_name)

    def auth_flow(self, request: httpx.Request):
        credentials = self.session.get_credentials()
        if credentials is None:
            raise NoCredentialsError()  # noqa: TRY301

        frozen = credentials.get_frozen_credentials()
        aws_request = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=dict(request.headers),
        )
        SigV4Auth(frozen, self.service_name, self.region_name).add_auth(aws_request)
        request.headers.update(dict(aws_request.headers.items()))
        yield request


def _build_gateway_connection():
    """Build connection payload for the AgentCore MCP gateway."""
    gateway_url = GATEWAY_URL
    if not gateway_url:
        return None

    headers = {"Content-Type": "application/json"}
    connection = {
        "transport": "streamable_http",
        "url": gateway_url,
        "headers": headers,
    }

    if GATEWAY_AUTH_MODE == "IAM":
        connection["auth"] = SigV4HTTPXAuth(SIGV4_SERVICE_NAME, GATEWAY_REGION)
    elif GATEWAY_BEARER_TOKEN:
        token = GATEWAY_BEARER_TOKEN.strip()
        if token and not token.lower().startswith("bearer "):
            token = f"Bearer {token}"
        headers["Authorization"] = token
    else:
        logger.warning(
            "Gateway auth mode '%s' is not recognized; defaulting to unsigned HTTP calls.",
            GATEWAY_AUTH_MODE,
        )

    return connection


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
