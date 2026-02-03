from dotenv import load_dotenv

load_dotenv(".env.local")


from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain.agents import create_agent, AgentState
from langgraph.prebuilt import ToolNode
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing import Annotated, Union, Literal
import operator
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool


class CalculatorInput(BaseModel):
    op: Literal["add", "sub", "mul", "div"] = Field(
        description="Operation: add, sub, mul, div"
    )
    a: float = Field(description="First operand")
    b: float = Field(description="Second operand")


@tool("calculator", args_schema=CalculatorInput)
def calculator(op: str, a: float, b: float) -> float:
    """Perform basic arithmetic operations. If you have any basic arithmetic problem, just use this tool"""

    if op == "add":
        return a + b
    elif op == "sub":
        return a - b
    elif op == "mul":
        return a * b
    elif op == "div":
        if b == 0:
            raise ValueError("Division by zero")
        return a / b
    else:
        raise ValueError(f"Unknown operation: {op}")


llm = init_chat_model(
    model="qwen2.5:14b-instruct",
    model_provider="ollama",
    base_url="http://192.168.1.52:11434",
    temperature=0.0,
)
llm_smaller = init_chat_model(
    model="qwen2.5:7b-instruct",
    model_provider="ollama",
    base_url="http://192.168.1.52:11434",
    temperature=0.0,
)
agent = create_agent(llm_smaller, [calculator])


class Plan(BaseModel):
    """Plan to follow in future"""

    steps: list[str] = Field(
        description="different steps to follow, should be in sorted order"
    )


class Response(BaseModel):
    """response to user"""

    response: str


class Act(BaseModel):
    """action to perform"""

    action: Union[Response, Plan] = Field(
        description="Action to perform. If you want to respond to user, use Response. "
        "If you need to further use tools to get the answer, use Plan."
    )


class AllState(AgentState):
    input: str = Field(description="User input")
    plan: list[str] = Field(description="The whole plan")
    past_steps: Annotated[list[tuple], operator.add]
    response: str


async def plan_step(state: AllState):
    planner = llm.with_structured_output(Plan)
    system_prompt = SystemMessage(
        content="For the given objective, come up with a simple step by step plan. \
This plan should involve individual tasks, that if executed correctly will yield the correct answer. Do not add any superfluous steps. \
The result of the final step should be the final answer. Make sure that each step has all the information needed - do not skip steps."
    )
    plan: Plan = await planner.ainvoke(
        [system_prompt] + [HumanMessage(content=state["input"])]
    )
    return {"plan": plan.steps}


async def replan_step(state: AllState):
    replanner = llm.with_structured_output(Act)
    system_prompt = SystemMessage(
        content=f"""
# ROLE
You are a replanning controller.

# OBJECTIVE
Decide whether the user's objective can be fully answered
using ONLY the information in past_steps.

# DECISION RULES

1. If past_steps already contain a factual answer, a computed result,
   or all information required to answer the user's question:
   - You MUST synthesize a final Response to the user.
   - Do NOT create a new plan.
   - Do NOT perform new reasoning steps or calculations.

2. If past_steps do NOT contain enough information to directly answer
   the user's objective:
   - Create a new Plan.
   - The new plan should only include steps that must be executed
     by the agent (tools or actions).
   - Do NOT include explanatory or reasoning steps.

# STRICT CONSTRAINTS

- You MUST output exactly ONE of:
  - Response
  - Plan

- NEVER do the agent's work yourself.
- NEVER repeat or rephrase the original plan unless modification is required.
- Prefer answering over replanning whenever possible.

# INPUT CONTEXT
User objective:
{state['input']}

Your original plan was this:
{state['plan']}

You have currently done the follow steps:
{state['past_steps']}
"""
    )
    output: Act = await replanner.ainvoke([system_prompt])

    if isinstance(output.action, Response):
        return {"response": output.action.response}
    else:
        return {"plan": output.action.steps}


async def execute_step(state: AllState):
    plan = state["plan"]
    task = plan[0]
    task_formatted = f"""You are tasked with executing step , {task}."""

    agent_response = await agent.ainvoke({"messages": [("user", task_formatted)]})
    return {
        "past_steps": [(task, agent_response["messages"][-1].content)],
    }


def should_continue(state: AllState) -> Literal["agent", END]:
    if "response" in state and state["response"]:
        return END
    return "agent"


workflow = StateGraph(AllState)

workflow.add_node("planner", plan_step)
workflow.add_node("agent", execute_step)
workflow.add_node("replanner", replan_step)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "agent")
workflow.add_edge("agent", "replanner")
workflow.add_conditional_edges("replanner", should_continue, ["agent", END])

graph = workflow.compile()
