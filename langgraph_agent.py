from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
import operator

# ─── STEP 1: Define state ─────────────────────────────────────
# State is what flows through every node in the graph
# messages accumulates — every node can add to it

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

# ─── STEP 2: Define tools ─────────────────────────────────────
# LangChain @tool decorator makes descriptions automatic

@tool
def get_tax_rate(filing_status: str) -> str:
    """Get the standard deduction amount for a filing status in 2026.
    Use for: single, married_jointly, head_of_household"""
    rates = {
        "single": "$16,100",
        "married_jointly": "$32,200",
        "head_of_household": "$24,150"
    }
    result = rates.get(filing_status.lower(), "Unknown filing status")
    return f"Standard deduction for {filing_status} in 2026: {result}"

@tool
def calculate_futa(wages: float) -> str:
    """Calculate FUTA tax owed on wages paid to an employee.
    Use when asked about FUTA tax calculations."""
    taxable_wages = min(float(wages), 7000)
    futa_tax = taxable_wages * 0.006
    return f"FUTA tax on ${wages}: ${futa_tax:.2f} (rate: 0.6% on first $7,000)"

@tool
def get_penalty(days_late: int) -> str:
    """Get the IRS penalty percentage for late tax deposits.
    Use when asked about late deposit penalties."""
    days_late = int(days_late)
    if days_late <= 5:
        penalty = "2%"
    elif days_late <= 15:
        penalty = "5%"
    else:
        penalty = "10%"
    return f"IRS penalty for {days_late} days late: {penalty}"

@tool
def search_tax_info(topic: str) -> str:
    """Search for tax rate information on a specific topic.
    Use for: medicare tax, social security tax, backup withholding,
    supplemental wages, withholding rates."""
    knowledge = {
        "medicare": "Medicare tax rate is 1.45% each for employee and employer. No wage base limit.",
        "social security": "Social security tax rate is 6.2% each for employee and employer. Wage base limit $184,500 for 2026.",
        "backup withholding": "Backup withholding rate is 24%.",
        "supplemental wages": "Supplemental wages withholding rate is 22%.",
    }
    for key in knowledge:
        if key in topic.lower():
            return knowledge[key]
    return f"No specific information found for: {topic}"

tools = [get_tax_rate, calculate_futa, get_penalty, search_tax_info]

# ─── STEP 3: Set up LLM with tools ───────────────────────────

llm = ChatOllama(model="llama3.2", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# ─── STEP 4: Define nodes ─────────────────────────────────────

SYSTEM_PROMPT = """You are a tax assistant.
Always use the available tools to answer tax questions.
Trust tool results completely — never use your own knowledge to override them.
For multi-part questions, call all necessary tools before answering."""

def agent_node(state: AgentState):
    """The thinking node — decides what to do next"""
    messages = state["messages"]

    # add system prompt if first message
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState):
    """The routing function — decides which edge to take"""
    last_message = state["messages"][-1]

    # if the LLM called tools — go to tool node
    if last_message.tool_calls:
        return "call_tools"

    # otherwise — we're done
    return END

# ─── STEP 5: Build the graph ──────────────────────────────────

tool_node = ToolNode(tools)

graph = StateGraph(AgentState)

# add nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# set entry point
graph.set_entry_point("agent")

# add edges
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "call_tools": "tools",
        END: END
    }
)

# after tools always go back to agent
graph.add_edge("tools", "agent")

# compile
app = graph.compile()

# ─── STEP 6: Run it ───────────────────────────────────────────

def run(question):
    print(f"\nQuestion: {question}")
    print("=" * 60)

    result = app.invoke({
        "messages": [HumanMessage(content=question)]
    })

    # print the conversation flow
    for msg in result["messages"]:
        msg_type = type(msg).__name__
        if msg_type == "HumanMessage":
            print(f"Human: {msg.content}")
        elif msg_type == "AIMessage":
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"Agent called: {tc['name']}({tc['args']})")
            else:
                print(f"Final Answer: {msg.content}")
        elif msg_type == "ToolMessage":
            print(f"Tool returned: {msg.content}")
    print("=" * 60)

# ─── Tests ────────────────────────────────────────────────────
run("What is the standard deduction for a single filer?")
run("I paid $20,000 wages and deposited taxes 12 days late. What is my FUTA tax and penalty?")
run("What are the Medicare and social security tax rates?")