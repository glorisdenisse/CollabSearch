"""Markdown for chat bubbles (option lists, prompts for custom input, status and errors).

Texts come from the notebook. Its multi-line messages were indented in the
source, which Markdown renders as code blocks, so they are dedented here.
"""

from __future__ import annotations

# Prefixes that mark status bubbles (skipped when looking for the last real answer).
STATUS_PREFIXES = ("🔄", "✅", "❌", "⚠️", "🎯", "📝", "🔧")


def intent_options_message(options: list[str]) -> str:
    lines = ["🎯 **Please clarify your intent:**\n", "Select the option that best matches what you're looking for:\n"]
    lines += [f"**Option {i}:** {opt}\n" for i, opt in enumerate(options, 1)]
    lines += ["**Option 4:** 🔧 **Other** - Specify your own topic/domain\n",
              "👇 **Click the corresponding Option button below to proceed.**"]
    return "\n".join(lines)


def answer_type_options_message(options: list[str]) -> str:
    lines = ["📝 **What type of answer do you need?**\n", "Choose the response format that best fits your needs:\n"]
    lines += [f"**Option {i}:** {opt}\n" for i, opt in enumerate(options, 1)]
    lines += ["**Option 4:** 🔧 **Other** - Specify your preferred answer format\n",
              "👇 **Click the corresponding Option button below.**"]
    return "\n".join(lines)


def custom_topic_request() -> str:
    return (
        "🔧 **Custom Topic Selection**\n\n"
        "The provided options don't match what you're looking for? No problem!\n\n"
        "Please specify your preferred topic or domain in the text box below. For example:\n"
        '- "Python machine learning"\n'
        '- "Apple company stock"\n'
        '- "Java coffee brewing"\n\n'
        "*Tip: Be as specific as possible to get the best results.*"
    )


def custom_answer_type_request() -> str:
    return (
        "🔧 **Custom Answer Type**\n\n"
        "Need a different type of response? Please specify what kind of answer you're looking for:\n\n"
        "Examples:\n"
        '- "Step-by-step tutorial"\n'
        '- "Pros and cons comparison"\n'
        '- "Historical timeline"\n'
        '- "Technical specifications"\n\n'
        "*Tip: Describe the format or style of response you prefer.*"
    )


def processing_message(query: str, custom_answer_type: str | None = None) -> str:
    if custom_answer_type:
        return (f"🔄 **Processing your analysis...**\n\nAnalyzing '{query}' "
                f"with custom answer type: {custom_answer_type}")
    return f"🔄 **Processing your analysis...**\n\nAnalyzing '{query}' using the COLA framework..."


EMPTY_CUSTOM_INPUT = "❌ Please enter your custom option before submitting."
CUSTOM_CANCELLED = "❌ **Custom input cancelled.** Please select one of the options below."


def pipeline_error(error: str) -> str:
    return f"❌ **Error during analysis:** {error}"


def disambiguation_error(error: str) -> str:
    return f"❌ **Error in intent disambiguation:** {error}"


def rag_unavailable_message(reason: str) -> str:
    """Explain why fact-checking can't run yet (no query, analysis incomplete, ...)."""
    if reason == "no_query":
        return (
            "❌ **No query to enhance yet!**\n\n"
            "Please follow these steps:\n"
            "1. 📝 **Submit your question** in the text box above\n"
            "2. 🎯 **Select your preferred topic focus** (Option 1, 2, or 3)\n"
            "3. 📋 **Choose your answer type** (Option 1, 2, or 3)\n"
            "4. ⏳ **Wait for the analysis to complete**\n"
            "5. 🔄 **Then click this button** to enhance with current information\n\n"
            "*The RAG enhancement works best after you've received an initial analysis.*"
        )
    if reason == "in_progress":
        return (
            "⚠️ **Analysis still in progress!**\n\n"
            "Your query is being processed through the COLA framework. Please:\n"
            "- 🎯 **Complete the topic selection** if prompted\n"
            "- 📋 **Complete the answer type selection** if prompted\n"
            "- ⏳ **Wait for the initial analysis to finish**\n\n"
            "*RAG enhancement will be available once the analysis is complete.*"
        )
    if reason == "no_answer":
        return (
            "❌ **No analysis found to enhance.**\n\n"
            "Please ensure you have:\n"
            "1. ✅ **Submitted a complete query**\n"
            "2. ✅ **Received an analysis response**\n"
            "3. ✅ **Completed the COLA framework process**\n\n"
            "*Then try the RAG enhancement again.*"
        )
    if reason == "disabled":
        return "❌ **Fact checking is disabled.** Set `rag.enabled: true` in config/config.yaml."
    return f"❌ **Fact checking unavailable:** {reason}"


def rag_processing_message(query: str) -> str:
    short = query[:100] + ("..." if len(query) > 100 else "")
    return (f"🔄 **Enhancing your analysis with current information...**\n\n**Your Query:** {short}\n\n"
            "🔍 Searching for the latest information to update and validate the analysis...")


def rag_success_message(enhanced: str) -> str:
    return (f"✅ **Analysis Enhanced with Current Information!**\n\n{enhanced}\n\n---\n"
            "*💡 This response combines your original analysis with the latest available information "
            "for accuracy and relevance.*")


def rag_failure_message(error: str) -> str:
    return (
        "**RAG Enhancement Notice:**\n\n"
        f"The current information lookup encountered an issue: {error}\n\n"
        "**Your original analysis remains valid and complete.** This enhancement failure doesn't affect "
        "the quality of the previous response.\n\n"
        "*You can try the enhancement again or continue with the existing analysis.*"
    )
