import ollama
import json

# ─── STEP 1: Define your tools ───────────────────────────────
# These are real Python functions the LLM can call

def get_tax_rate(filing_status: str) -> str:
    """Returns the standard deduction for a given filing status in 2026"""
    rates = {
        "single": "$16,100",
        "married_jointly": "$32,200",
        "head_of_household": "$24,150"
    }
    result = rates.get(filing_status.lower(), "Unknown filing status")
    return f"Standard deduction for {filing_status}: {result}"

def calculate_futa(wages: float) -> str:
    """Calculates FUTA tax owed based on wages paid"""
    wages = float(str(wages).replace("$", "").replace(",", ""))
    taxable_wages = min(wages, 7000)
    futa_tax = taxable_wages * 0.006
    return f"FUTA tax on ${wages} wages: ${futa_tax:.2f} (taxable wages capped at $7,000)"

def get_penalty(days_late: int) -> str:
    """Returns the IRS penalty percentage for late tax deposits"""
    days_late = int(days_late)
    if days_late <= 5:
        penalty = "2%"
    elif days_late <= 15:
        penalty = "5%"
    else:
        penalty = "10%"
    return f"Penalty for {days_late} days late: {penalty}"

# ─── STEP 2: Describe tools to the LLM ───────────────────────
# This is the function calling schema — how LLM knows what tools exist

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_tax_rate",
            "description": "Get the standard deduction amount for a filing status",
            "parameters": {
                "type": "object",
                "properties": {
                    "filing_status": {
                        "type": "string",
                        "description": "Filing status: single, married_jointly, or head_of_household"
                    }
                },
                "required": ["filing_status"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_futa",
            "description": "Calculate FUTA tax owed on wages paid to employees",
            "parameters": {
                "type": "object",
                "properties": {
                    "wages": {
                        "type": "number",
                        "description": "Total wages paid to the employee"
                    }
                },
                "required": ["wages"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_penalty",
            "description": "Get IRS penalty percentage for late tax deposits",
            "parameters": {
                "type": "object",
                "properties": {
                    "days_late": {
                        "type": "integer",
                        "description": "Number of days the deposit is late"
                    }
                },
                "required": ["days_late"]
            }
        }
    }
]

# ─── STEP 3: Tool registry ────────────────────────────────────
# Maps tool names to actual functions

tool_registry = {
    "get_tax_rate": get_tax_rate,
    "calculate_futa": calculate_futa,
    "get_penalty": get_penalty
}

# ─── STEP 4: The agent loop ───────────────────────────────────

def run(user_message):
    print(f"\nUser: {user_message}")
    print("-" * 50)

    messages = [{"role": "user", "content": user_message}]

    # first LLM call — does it want to use a tool?
    response = ollama.chat(
        model="llama3.2",
        messages=messages,
        tools=tools
    )

    message = response["message"]

    # did the LLM decide to call a tool?
    if message.get("tool_calls"):
        for tool_call in message["tool_calls"]:
            tool_name = tool_call["function"]["name"]
            tool_args = tool_call["function"]["arguments"]

            print(f"LLM decided to call: {tool_name}")
            print(f"With arguments: {tool_args}")

            # actually run the function
            tool_fn = tool_registry[tool_name]
            tool_result = tool_fn(**tool_args)

            print(f"Tool returned: {tool_result}")
            print("-" * 50)

            # give result back to LLM
            messages.append({"role": "assistant", "content": "", "tool_calls": [tool_call]})
            messages.append({"role": "tool", "content": tool_result})

        # second LLM call — generate final answer using tool result
        final_response = ollama.chat(
            model="llama3.2",
            messages=messages
        )
        print(f"Final answer: {final_response['message']['content']}")

    else:
        # LLM answered directly without tools
        print(f"Direct answer: {message['content']}")

# ─── TEST ─────────────────────────────────────────────────────
run("What is the standard deduction for a single filer?")
run("How much FUTA tax do I owe on $15,000 of wages?")
run("I deposited my taxes 8 days late. What is my penalty?")
run("What is the weather in Bengaluru?")