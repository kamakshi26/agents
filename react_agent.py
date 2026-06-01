import ollama
import json

# ─── Tools ───────────────────────────────────────────────────

def get_tax_rate(filing_status: str) -> str:
    rates = {
        "single": "$16,100",
        "married_jointly": "$32,200",
        "head_of_household": "$24,150"
    }
    result = rates.get(filing_status.lower(), "Unknown filing status")
    return f"Standard deduction for {filing_status}: {result}"

def calculate_futa(wages: float) -> str:
    taxable_wages = min(float(wages), 7000)
    futa_tax = taxable_wages * 0.006
    return f"FUTA tax: ${futa_tax:.2f} (taxable wages capped at $7,000)"

def get_penalty(days_late: int) -> str:
    days_late = int(days_late)
    if days_late <= 5:
        penalty = "2%"
    elif days_late <= 15:
        penalty = "5%"
    else:
        penalty = "10%"
    return f"Penalty for {days_late} days late: {penalty}"

def search_tax_info(topic: str) -> str:
    """Simulates a knowledge base search"""
    knowledge = {
        "medicare": "Medicare tax rate is 1.45% each for employee and employer. No wage base limit.",
        "social security": "Social security tax rate is 6.2% each. Wage base limit is $184,500 for 2026.",
        "backup withholding": "Backup withholding rate is 24%.",
        "supplemental wages": "Supplemental wages withholding rate is 22%.",
    }
    for key in knowledge:
        if key in topic.lower():
            return knowledge[key]
    return f"No specific information found for: {topic}"

tool_registry = {
    "get_tax_rate": get_tax_rate,
    "calculate_futa": calculate_futa,
    "get_penalty": get_penalty,
    "search_tax_info": search_tax_info
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_tax_rate",
            "description": "Get the standard deduction DOLLAR AMOUNT for a specific filing status — single, married, or head of household. Use this ONLY for deduction amounts, not for tax rates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filing_status": {"type": "string", "description": "single, married_jointly, or head_of_household"}
                },
                "required": ["filing_status"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_futa",
            "description": "Calculate FUTA tax on wages",
            "parameters": {
                "type": "object",
                "properties": {
                    "wages": {"type": "number", "description": "Total wages paid"}
                },
                "required": ["wages"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_penalty",
            "description": "Get IRS penalty for late tax deposits",
            "parameters": {
                "type": "object",
                "properties": {
                    "days_late": {"type": "integer", "description": "Number of days late"}
                },
                "required": ["days_late"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_tax_info",
            "description": "Search for general tax information on a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Tax topic to search for"}
                },
                "required": ["topic"]
            }
        }
    }
]

# ─── ReAct Agent Loop ─────────────────────────────────────────

def react_agent(user_message, max_steps=5):
    print(f"\nQuestion: {user_message}")
    print("=" * 60)

    messages = [
        {
            "role": "system",
            "content": """You are a tax assistant that thinks step by step.
Before calling any tool, explain your reasoning.
Always trust tool results completely — never recalculate.
When you have enough information to answer, give a clear final answer.
For multi-part questions, gather all information before answering."""
        },
        {"role": "user", "content": user_message}
    ]

    step = 0

    while step < max_steps:
        step += 1
        print(f"\nStep {step}:")

        response = ollama.chat(
            model="llama3.2",
            messages=messages,
            tools=tools
        )

        message = response["message"]

        # did LLM want to call a tool?
        if message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                tool_name = tool_call["function"]["name"]
                tool_args = tool_call["function"]["arguments"]

                print(f"  Action: {tool_name}({tool_args})")

                # run the tool
                tool_fn = tool_registry[tool_name]
                tool_result = tool_fn(**tool_args)

                print(f"  Observation: {tool_result}")

                # add to message history
                messages.append({
                    "role": "assistant",
                    "content": message.get("content", ""),
                    "tool_calls": [tool_call]
                })
                messages.append({
                    "role": "tool",
                    "content": tool_result
                })

        else:
            # LLM gave a final answer — no more tool calls needed
            final_answer = message["content"]
            if final_answer and len(final_answer) > 10:
                print(f"\nFinal Answer: {final_answer}")
                break
            else:
                # small model gave empty response — ask it to summarise
                messages.append({"role": "assistant", "content": final_answer})
                messages.append({"role": "user", "content": "Please summarise your findings in a clear answer."})

    print("\n" + "=" * 60)

# ─── Test with multi-step questions ──────────────────────────

# single step — one tool call needed
react_agent("What is the standard deduction for married filing jointly?")

# two step — needs two tool calls
react_agent("I paid $20,000 in wages and deposited taxes 12 days late. What is my FUTA tax and my penalty?")

# search + reason
react_agent("What are the Medicare and social security tax rates?")