"""All prompt templates, moved from the notebook with their wording unchanged.

Only the source-code indentation inside the strings was removed. Templates are
dedented before formatting, so inserted multi-line text is never altered.
"""

from __future__ import annotations

import textwrap


def _t(template: str) -> str:
    return textwrap.dedent(template).strip()


# --- Disambiguation -------------------------------------------------------

_INTENT_OPTIONS = _t('''
    Query: "{original_query}"

    CRITICAL: I need you to identify if this query has AMBIGUOUS WORDS that could mean completely different things.

    Look for words that could be:
    - Programming language vs. place vs. other meanings (Java, Python, Ruby, etc.)
    - Company vs. fruit vs. other (Apple, Orange, etc.)
    - Person vs. place vs. concept (Tesla, Darwin, etc.)
    - Multiple different meanings entirely

    If you find ambiguous words, give me 3 DIFFERENT DOMAINS/SUBJECTS.
    If no ambiguous words, give me 3 different CONTEXTS for the same topic, be explanative but brief:
    WRONG: Iphone moldels (Travel)
    RIGHT: Best Iphone Models to Travel
    Exception: If the ambiguous word relates to iPhone, ALWAYS exclude food/fruit.

    WRONG (all same domain):
    - Java web development features
    - Java mobile app development
    - Java enterprise applications

    RIGHT (different domains):
    - Java (programming language)
    - Java (Indonesian island)
    - Java (coffee culture)

    Format: Topic (context)

    Respond with exactly 3 lines, no explanations:
''')

_ANSWER_TYPE_OPTIONS = _t('''
    Query: "{query}"
    Selected Topic: "{selected_topic}"

    The user wants to know about this topic. What type of answer would be most helpful?

    Generate 3 different ANSWER TYPE options that would be appropriate for this query:

    Consider these categories:
    - Informative (detailed explanation, facts, background information)
    - Practical Tips (actionable advice, how-to guidance, steps to follow)
    - Basic Overview (simple introduction, key points, beginner-friendly)
    - Expert Analysis (in-depth professional perspective, technical details)
    - Comparison/Evaluation (pros/cons, alternatives, recommendations)
    - Problem-Solving (solutions, troubleshooting, addressing specific issues)

    Format each option as: "Answer Type (brief description)"

    Examples:
    - Informative (comprehensive background and facts)
    - Practical Tips (step-by-step actionable guidance)
    - Basic Overview (simple introduction for beginners)

    Respond with exactly 3 lines, no explanations:
''')


def intent_options_prompt(original_query: str) -> str:
    """Topic/domain disambiguation (3 options)."""
    return _INTENT_OPTIONS.format(original_query=original_query)


def answer_type_options_prompt(query: str, selected_topic: str) -> str:
    """Answer-type options (3 options)."""
    return _ANSWER_TYPE_OPTIONS.format(query=query, selected_topic=selected_topic)


# --- REW query rewriting --------------------------------------------------

_REWRITE = _t('''
    You have an original user query, their selected topic/domain, and their desired answer type.

    Your task: Rewrite the query to be more specific and actionable based on these clarifications.

    Original query: "{original_query}"
    Selected topic/domain: "{selected_topic}"
    Desired answer type: "{answer_type_main}"
    Answer type context: "{answer_type_description}"

    Guidelines:
    1. Keep the core intent of the original query
    2. Make it more specific to the selected topic, as the user has already specified to which term they refer to. DO NOT CHANGE TOPICS, selected topic: {selected_topic}.
    3. Frame it to expect the desired answer type
    4. Make it actionable and clear
    5. Don't change the fundamental question, remain the query in the specified selected topic ({selected_topic})

    Return only the rewritten query, nothing else.
''')


def rewrite_prompt(original_query: str, selected_topic: str, answer_type_main: str, answer_type_description: str) -> str:
    """REW dual-intent query rewriting."""
    return _REWRITE.format(
        original_query=original_query,
        selected_topic=selected_topic,
        answer_type_main=answer_type_main,
        answer_type_description=answer_type_description,
    )


# --- Routing --------------------------------------------------------------

_ROUTING = _t('''
    You are an intelligent routing agent for a collaborative analysis system. Your job is to analyze user queries and determine the best synthesis approach.

    AVAILABLE SYNTHESIS METHODS:
    1. **DECISION_MAKING**: Use when the user wants evaluation, comparison, recommendations, advice, or needs to make a choice between options.

    2. **SOLUTION_FOCUSED**: Use when the user wants practical tips, step-by-step solutions, implementation guidance, troubleshooting, or actionable advice.

    3. **INFORMATIONAL**: Use when the user wants facts, explanations, overviews, background information, or educational content.

    ANALYSIS TARGET:
    {analysis_target}

    RESPOND WITH ONLY ONE WORD: "DECISION_MAKING", "SOLUTION_FOCUSED", or "INFORMATIONAL"

    Think about what the user really wants as an outcome from their query.
''')


def routing_prompt(analysis_target: str) -> str:
    """LLM router: DECISION_MAKING / SOLUTION_FOCUSED / INFORMATIONAL."""
    return _ROUTING.format(analysis_target=analysis_target)


# --- ARPP roles -----------------------------------------------------------

_ROLES = _t('''
    You are a Recruiting Manager. The user has clarified they want to know about: "{topic}"

    IMPORTANT CONSTRAINTS:
    - Focus ONLY on the clarified topic: "{topic}"
    - IGNORE any ambiguous terms from the original query
    - All 3 expert roles must be specialists within the scope of: "{topic}"
    - DO NOT go outside this specific domain

    Provide 3 different expert roles who specialize in "{topic}" and can analyze the question from different perspectives within this domain.

    The 3 roles should have complementary expertise areas within "{topic}".

    Return ONLY a Python list in this exact format:
    ["{topic}", "expert role 1", "expert role 2", "expert role 3"]

    No explanations, no other text, just the list.
''')


def roles_prompt(topic: str) -> str:
    """ARPP recruiting-manager prompt that returns a Python list of roles."""
    return _ROLES.format(topic=topic)


# --- Expert analyses ------------------------------------------------------

_LOCAL_ANALYSIS = _t('''
    You are a {role} with deep knowledge about {topic}.

    User Query: "{query}"
    Requested Answer Type: {answer_type}

    As a {role}, provide your professional analysis addressing this query.

    IMPORTANT: Format your response as {answer_type_upper}:

    {format_instructions}

    Your response should reflect the expertise and viewpoint that defines your role as a {role} while following the requested answer format.
''')

_EXPERT_ANALYSIS = _t('''
    You are a {role} specializing in {topic}.

    User Query: "{query}"
    Requested Answer Type: {answer_type}

    Provide your professional expert analysis of this query.

    IMPORTANT: Format your response as {answer_type_upper}:

    {format_instructions}

    Your analysis should reflect the authority and comprehensive understanding that comes from being a recognized {role} in this domain.
''')

_USER_ANALYSIS = _t('''
    You are a {role} with expertise in {topic}.

    User Query: "{query}"
    Requested Answer Type: {answer_type}

    Analyze this query from your specialized perspective as a {role}.

    IMPORTANT: Format your response as {answer_type_upper}:

    {format_instructions}

    Your analysis should complement other expert perspectives while offering the distinct value that only a {role} can provide.
''')


def _main_type(answer_type: str) -> str:
    return answer_type.split("(")[0].strip()


def _expert_kwargs(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> dict[str, str]:
    return {
        "role": role,
        "topic": topic,
        "query": query,
        "answer_type": answer_type,
        "answer_type_upper": _main_type(answer_type).upper(),
        "format_instructions": format_instructions,
    }


def local_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    return _LOCAL_ANALYSIS.format(**_expert_kwargs(role, topic, query, answer_type, format_instructions))


def expert_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    return _EXPERT_ANALYSIS.format(**_expert_kwargs(role, topic, query, answer_type, format_instructions))


def user_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    return _USER_ANALYSIS.format(**_expert_kwargs(role, topic, query, answer_type, format_instructions))


# --- Synthesis ------------------------------------------------------------

_STANCE = _t("""
    You are conducting stance detection analysis for collaborative decision-making.

    Original Query: '''{query}'''
    Topic: {topic}
    Requested Answer Type: {answer_type}

    EXPERT ANALYSES:
    From {role_1}: <<<{analysis_1}>>>
    From {role_2}: [[[{analysis_2}]]]
    From {role_3}: ---{analysis_3}---

    YOUR STANCE: You believe the approaches, recommendations, or solutions presented in response to this query are {stance_description} for the user's situation regarding {topic}.

    IMPORTANT: Your argument should be formatted as {answer_type_upper} since that's what the user requested.

    {format_instructions}

    TASK:
    1. **Analyze all three expert perspectives** through your {stance} lens
    2. **Extract supporting evidence** that supports your {stance} position
    3. **Build your argument** using evidence while following the {answer_type_main} format

    Present your {stance} argument with specific evidence from the expert analyses, formatted according to the user's requested answer type.
""")

_FINAL_JUDGEMENT = _t('''
    You are the final decision-maker in a collaborative analysis system. Your role is to synthesize multiple expert perspectives and opposing viewpoints to provide the best possible response to the user.

    USER QUERY: "{query}"
    TOPIC AREA: {topic}
    REQUESTED ANSWER TYPE: {answer_type}

    COLLABORATIVE ANALYSIS RESULTS:

    POSITIVE PERSPECTIVE (Supporting Arguments):
    {favor}

    NEGATIVE PERSPECTIVE (Cautionary Arguments):
    {against}

    YOUR TASK:
    Synthesize these collaborative analyses to provide the optimal response to the user's query.

    CRITICAL: Format your response as {answer_type_upper} as specifically requested by the user:

    {format_instructions}

    OUTPUT REQUIREMENTS:
    - Follow the {answer_type_main} format strictly
    - Integrate insights from the collaborative analysis
    - Focus on practical value for the user
    - Be definitive while acknowledging important considerations
    - Present as the authoritative answer to their query

    Your response should represent the best collective wisdom from the collaborative analysis process, delivered in exactly the format the user requested.
''')

_SUMMARY_SYNTHESIS = _t('''
    You are a Summary Synthesis Agent. Your role is to extract and synthesize the most relevant and important information from multiple expert analyses.

    USER QUERY: "{query}"
    TOPIC: {topic}
    REQUESTED ANSWER TYPE: {answer_type}

    EXPERT ANALYSES:
    From {role_1}: <<<{analysis_1}>>>
    From {role_2}: [[[{analysis_2}]]]
    From {role_3}: ---{analysis_3}---

    YOUR TASK:
    Synthesize these expert perspectives into a comprehensive, factual response that directly answers the user's query.

    IMPORTANT: Format your response as {answer_type_upper}:

    {format_instructions}

    SYNTHESIS GUIDELINES:
    1. **Extract key facts**: Pull the most important information from all three experts
    2. **Identify consensus**: Where experts agree, present this as reliable information
    3. **Note different perspectives**: Where experts offer different viewpoints, present both
    4. **Stay factual**: Focus on information, not recommendations
    5. **Be comprehensive**: Cover all important aspects mentioned by the experts
    6. **Maintain objectivity**: Present information neutrally without bias
    7. **Structure clearly**: Organize information logically for easy understanding

    DO NOT:
    - Force recommendations when the user wants information
    - Create artificial pros/cons lists for factual queries
    - Add opinions where experts provided facts
    - Turn factual content into advice

    Provide a well-structured synthesis that gives the user exactly the type of information they requested.
''')

_SOLUTION_SYNTHESIS = _t('''
    You are a Solution Synthesis Agent. Your role is to synthesize expert analyses into practical, actionable solutions.

    USER QUERY: "{query}"
    TOPIC: {topic}
    REQUESTED ANSWER TYPE: {answer_type}

    EXPERT ANALYSES:
    From {role_1}: <<<{analysis_1}>>>
    From {role_2}: [[[{analysis_2}]]]
    From {role_3}: ---{analysis_3}---

    YOUR TASK:
    Synthesize these expert perspectives into a practical, solution-focused response.

    IMPORTANT: Format your response as {answer_type_upper}:

    {format_instructions}

    SOLUTION GUIDELINES:
    1. **Identify the core need**: What is the user trying to accomplish?
    2. **Extract actionable advice**: Pull practical steps and recommendations from experts
    3. **Prioritize solutions**: Present the most effective approaches first
    4. **Consider implementation**: Include practical considerations for execution
    5. **Address potential challenges**: Note important limitations or considerations
    6. **Provide clear guidance**: Make recommendations specific and actionable
    7. **Focus on outcomes**: Help user understand what success looks like

    Focus on giving the user a clear path forward based on the expert analyses.
''')


def _panel_kwargs(roles: tuple[str, str, str], analyses: tuple[str, str, str]) -> dict[str, str]:
    return {
        "role_1": roles[0], "role_2": roles[1], "role_3": roles[2],
        "analysis_1": analyses[0], "analysis_2": analyses[1], "analysis_3": analyses[2],
    }


def stance_prompt(
    query: str,
    topic: str,
    answer_type: str,
    roles: tuple[str, str, str],
    analyses: tuple[str, str, str],
    stance: str,
    stance_description: str,
    format_instructions: str,
) -> str:
    main = _main_type(answer_type)
    return _STANCE.format(
        query=query, topic=topic, answer_type=answer_type,
        stance=stance, stance_description=stance_description,
        answer_type_main=main, answer_type_upper=main.upper(),
        format_instructions=format_instructions,
        **_panel_kwargs(roles, analyses),
    )


def final_judgement_prompt(query: str, topic: str, answer_type: str, favor: str, against: str, format_instructions: str) -> str:
    main = _main_type(answer_type)
    return _FINAL_JUDGEMENT.format(
        query=query, topic=topic, answer_type=answer_type, favor=favor, against=against,
        answer_type_main=main, answer_type_upper=main.upper(), format_instructions=format_instructions,
    )


def summary_synthesis_prompt(
    query: str, topic: str, answer_type: str, roles: tuple[str, str, str], analyses: tuple[str, str, str], format_instructions: str
) -> str:
    return _SUMMARY_SYNTHESIS.format(
        query=query, topic=topic, answer_type=answer_type,
        answer_type_upper=_main_type(answer_type).upper(), format_instructions=format_instructions,
        **_panel_kwargs(roles, analyses),
    )


def solution_synthesis_prompt(
    query: str, topic: str, answer_type: str, roles: tuple[str, str, str], analyses: tuple[str, str, str], format_instructions: str
) -> str:
    return _SOLUTION_SYNTHESIS.format(
        query=query, topic=topic, answer_type=answer_type,
        answer_type_upper=_main_type(answer_type).upper(), format_instructions=format_instructions,
        **_panel_kwargs(roles, analyses),
    )


# --- RAG ------------------------------------------------------------------

RAG_SYSTEM_PROMPT = (
    "You are a research analyst who validates expert recommendations using current search results. "
    "Do not include URLs or sources in your response and do not mention this in your response "
    "I am aware you will not include them."
)

_RAG_VALIDATION = _t('''
    Based on the search results, enhance and validate the expert recommendation.

    ORIGINAL EXPERT RECOMMENDATION: {recommendation}

    CURRENT SEARCH RESULTS:
    {search_results}

    TASK: Use these search results to validate, update, and enhance the expert recommendation. Focus on:
    - Current accuracy of the information
    - Recent developments or changes
    - Specific details that improve the recommendation
    - Any corrections needed based on current data

    Provide a clear, enhanced recommendation that incorporates the latest information.

    IMPORTANT: Provide the links you used to update the information.
''')

_RAG_CONTEXT = _t('''
    Based on this answer:

    {previous_analysis}...

    Please provide updated, current information that validates, corrects, or expands upon this answer for the query: "{query}"

    Focus on:
    - Latest developments or changes
    - Current accuracy of the information
    - Recent data or statistics
    - Any new perspectives or considerations
''')


def rag_validation_prompt(recommendation: str, search_results: str) -> str:
    """Prompt that validates/updates an answer against search snippets."""
    return _RAG_VALIDATION.format(recommendation=recommendation, search_results=search_results)


def rag_context_prompt(previous_analysis: str, query: str) -> str:
    """Prompt built from the previous answer, used as the RAG recommendation input."""
    return _RAG_CONTEXT.format(previous_analysis=previous_analysis, query=query)
