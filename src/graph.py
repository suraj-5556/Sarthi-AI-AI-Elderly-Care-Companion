import os
import sqlite3
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
os.environ.setdefault("LANGSMITH_OTEL_ONLY", "true")
os.environ.setdefault("LANGSMITH_TRACING", "true")

import logfire
from config import get_policy_violation_message
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langmem.short_term import SummarizationNode
from src.AICompanion import Companion

logfire.configure(send_to_logfire="if-token-present")

SAMPLE_CONFIG = {"configurable": {"thread_id": "1"}}


class CompanionState(MessagesState):
    audio_input: Any
    cleaned_audio: Any
    transcript: str
    guardrail_result: str
    summarized_messages: list[AnyMessage]
    context: dict[str, Any]
    response: str


def create_langgraph_graph(
    companion: Companion,
    checkpointer=None,
    db_path: str = "checkpoints.sqlite",
):
    """Build and compile the Companion LangGraph workflow."""
    summarization_node = SummarizationNode(
        model=companion.chat_client,
        max_tokens=512,
        max_tokens_before_summary=512,
        max_summary_tokens=128,
    )

    def clean_audio_node(state: CompanionState):
        cleaned = companion.clean_audio(state["audio_input"])
        return {"cleaned_audio": cleaned}

    def stt_node(state: CompanionState):
        # transcript = companion.stt(state["cleaned_audio"])
        transcript = companion.stt(state["audio_input"])
        return {"transcript": transcript}

    def guardrails_node(state: CompanionState):
        result = companion.guardrails(state["transcript"])[0]["text"]
        print("gardial node")   
        print(result)
        if "yes" in result.strip().lower():
            return {
                "guardrail_result": result,
                "messages": [HumanMessage(content=state["transcript"])],
            }
        return {"guardrail_result": result}

    def route_guardrails(state: CompanionState) -> Literal["yes", "no"]:
        result = state["guardrail_result"].strip().lower()
        print("route node")
        print(result)

        if result == "yes":
            return "yes"

        return "no"

    def chat_and_tts_node(state: CompanionState):
        messages = state.get("summarized_messages") or state["messages"]
        response = companion.chat_and_tts(messages)
        return {
            "response": response,
            "messages": [AIMessage(content=response)],
        }

    def policy_violation_node(state: CompanionState):
        msg = get_policy_violation_message(companion.language_code)
        companion.speak(msg)
        return {"response": msg}

    builder = StateGraph(CompanionState)
    builder.add_node("clean_audio", clean_audio_node)
    builder.add_node("stt", stt_node)
    builder.add_node("guardrails", guardrails_node)
    builder.add_node("summarize", summarization_node)
    builder.add_node("chat_and_tts", chat_and_tts_node)
    builder.add_node("policy_violation", policy_violation_node)

    # builder.add_edge(START, "clean_audio")
    # builder.add_edge("clean_audio", "stt")
    builder.add_edge(START, "stt")
    builder.add_edge("stt", "guardrails")
    builder.add_conditional_edges(
        "guardrails",
        route_guardrails,
        {"yes": "summarize", "no": "policy_violation"},
    )
    builder.add_edge("summarize", "chat_and_tts")
    builder.add_edge("chat_and_tts", END)
    builder.add_edge("policy_violation", END)

    if checkpointer is None:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    return builder.compile(checkpointer=checkpointer)


# companion = Companion("English")
# graph = create_langgraph_graph(companion)
# graph.invoke({"audio_input": "output/audio.wav"}, config=SAMPLE_CONFIG)

# from IPython.display import Image, display
# c = Companion("English")
# graph = create_langgraph_graph(companion=c,)
# import time
# time.sleep(10)
# print("started")

# graph.invoke({"audio_input": "audio.wav"}, config=SAMPLE_CONFIG)

# png_data = graph.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")