"""Unit tests for conversation-aware routing, rewriting, and prompt assembly."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from generation import prompt_templates as pt
from generation.inference import FinSightGenerator


def test_build_messages_with_history_injects_non_refusal_turns():
    history = [
        {"role": "user", "content": "What were Apple's net sales in FY2024?"},
        {"role": "assistant", "content": "Apple reported $391,035 million [SOURCE 1]."},
        {"role": "assistant", "content": pt.REFUSAL_MESSAGE},
    ]
    msgs = pt.build_messages_with_history("What about Microsoft?", "CONTEXT", history)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]
    assert msgs[0]["content"] == pt.CONVERSATIONAL_SYSTEM_PROMPT
    assert pt.REFUSAL_MESSAGE not in msgs[2]["content"]
    assert "What about Microsoft?" in msgs[-1]["content"]


def test_build_prompt_with_history_opens_assistant_turn():
    history = [{"role": "user", "content": "Hi"}]
    rendered = pt.build_prompt_with_history("What is revenue?", "CONTEXT", history)
    assert rendered.startswith(pt.BEGIN_OF_TEXT)
    assert rendered.endswith(f"{pt.START_HEADER}assistant{pt.END_HEADER}\n\n")


def test_classify_query_conversation_routing():
    history = [
        {"role": "user", "content": "How much did Apple spend on share repurchases in FY2024?"},
        {"role": "assistant", "content": "Apple spent $95.0 billion on share repurchases [SOURCE 1]."},
    ]
    assert FinSightGenerator.classify_query("I am talking about shares not value", history) == "rag"
    assert FinSightGenerator.classify_query("What about Microsoft?", history) == "rag"
    assert FinSightGenerator.classify_query("What about in 2023?", history) == "rag"
    assert FinSightGenerator.classify_query("Can you explain that in simpler terms?", history) == "general_finance"
    assert FinSightGenerator.classify_query("What is EBITDA?", history) == "general_finance"
    assert FinSightGenerator.classify_query("What was Tesla's revenue?", history) == "refuse"


def test_fallback_rewrite_carries_company_and_year():
    history = [
        {"role": "user", "content": "How much did Apple spend on share repurchases in FY2024?"},
    ]
    rewritten = FinSightGenerator._fallback_rewrite("I am talking about shares not value", history)
    assert "Apple" in rewritten
    assert "2024" in rewritten


def test_classify_query_handles_greeting_prefixes_and_interactive_reasoning():
    history = [
        {"role": "user", "content": "What was Apple's net sales in FY2024?"},
        {"role": "assistant", "content": "Apple reported $391.0B in FY2024 [SOURCE 1]."},
        {"role": "user", "content": "What about Microsoft?"},
        {"role": "assistant", "content": "Microsoft reported $245.1B in FY2024 [SOURCE 1]."},
    ]
    assert FinSightGenerator.classify_query("Hi, what was Apple's revenue in 2024?") == "rag"
    assert FinSightGenerator.classify_query("Okay, what about Amazon?", history) == "rag"
    assert FinSightGenerator.classify_query("What is the difference between those two numbers?", history) == "general_finance"
    assert FinSightGenerator.classify_query("Help me prepare a presentation on big tech margins") == "general_finance"
    assert FinSightGenerator.classify_query("Hello!") == "greeting"


def test_extract_tickers_and_year_supports_multi_company():
    tickers, year = FinSightGenerator.extract_tickers_and_year(
        "Compare Apple and Microsoft revenue in FY2024"
    )
    assert tickers == ["AAPL", "MSFT"]
    assert year == 2024

    tickers2, year2 = FinSightGenerator.extract_tickers_and_year(
        "Compare NVIDIA in 2023 and 2024"
    )
    assert tickers2 == ["NVDA"]
    assert year2 is None


def test_rewrite_preserves_self_contained_multi_company_query():
    gen = FinSightGenerator.__new__(FinSightGenerator)
    gen.backend = "domain_synthesis"
    gen.ollama_model = None
    gen.llm = None
    history = [
        {"role": "user", "content": "What was Apple's revenue in FY2024?"},
        {"role": "assistant", "content": "Apple reported $391.0B [SOURCE 1]."},
    ]
    q = "Compare Meta and NVIDIA's revenue in FY2024"
    assert gen.rewrite_with_context(q, history) == q


def test_self_inquiry_and_company_overview_routing():
    assert FinSightGenerator.classify_query("Tell me about U ?") == "greeting"
    assert FinSightGenerator.classify_query("Who are u?") == "greeting"
    assert FinSightGenerator.classify_query("What is amazon") == "rag"
    rq, sec = FinSightGenerator.prepare_rag_search("What is amazon")
    assert sec == "item_1"
    assert "business overview" in rq
    rq2, sec2 = FinSightGenerator.prepare_rag_search("What was Amazon's revenue in 2024?")
    assert sec2 is None
    assert rq2 == "What was Amazon's revenue in 2024?"


def test_unsupported_entity_never_inherits_prior_company_context():
    history = [
        {"role": "user", "content": "What were Apple's total net sales in FY2024?"},
        {"role": "assistant", "content": "Apple reported $391,035 million [SOURCE 1]."},
    ]
    assert FinSightGenerator.classify_query("Tell me the 2023 swiggy's shares", history) == "refuse"
    assert FinSightGenerator.classify_query("What about Zepto's 2024 revenue?", history) == "refuse"
    assert FinSightGenerator.classify_query("Who won the world cup?", history) == "refuse"
    # Valid follow-ups MUST still work!
    assert FinSightGenerator.classify_query("I am talking about shares not value", history) == "rag"
    assert FinSightGenerator.classify_query("What about in 2023?", history) == "rag"

    gen = FinSightGenerator.__new__(FinSightGenerator)
    gen.backend = "domain_synthesis"
    gen.ollama_model = None
    gen.llm = None
    assert "Apple" not in gen.rewrite_with_context("Tell me the 2023 swiggy's shares", history)
    assert "Swiggy" in gen.format_scope_refusal("Tell me the 2023 swiggy's shares")

