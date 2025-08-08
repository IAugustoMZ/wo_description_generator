import re
import json
import random
import logging
from src.tools import *
from pathlib import Path
from typing import TypedDict
from src.llm_tools import call_model
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


# Configure logging with timestamp
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class State(TypedDict):
    """State for the work order generation app."""
    wo_desc: str
    parts: list[str]
    possible_symptoms: list[str]
    possible_causes: list[str]
    failure_mode: str
    failure_mode_code: str
    equipment_class: str
    equipment_category: str
    pass1: bool
    pass1_comments :str
    pass2: bool
    pass2_comments: str

def possible_symptoms_agent(state: State) -> dict:
    """Fetch a list of possible symptoms for the given failure mode and equipment class using DuckDuckGo."""
    logger.info('Retrieving possible symptoms for failure mode: %s, equipment class: %s', state['failure_mode'], state['equipment_class'])
    query = (
        f"{state['failure_mode']} {state['equipment_class']} symptoms observable effects ISO 14224"
    )
    ddg_info = duckduckgo_search.invoke(query)

    template = """
    You are acting as a maintenance technician support assistant.

    Your task is to generate a list of possible observable symptoms for the failure mode {failure_mode} in the equipment class {equipment_class}.
    Use the web-based sources below:

    ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
    {ddg_info}

    Generate a list of symptoms that an operator or technician might observe in the field.
    Your answer should be only the list of symptoms, separated by commas, no explanations or additional text.
    """

    symptoms = call_model(
        template=template,
        failure_mode=state['failure_mode'],
        equipment_class=state['equipment_class'],
        ddg_info=ddg_info,
        model_type='reasoning',
        temperature=0.2
    )

    symptoms_list = symptoms.split('</think>')[1].strip().split(',')
    if symptoms_list:
        symptoms_list = [random.choice([s.strip() for s in symptoms_list if s.strip()])]
    logger.info('Possible symptom retrieved: %s', symptoms_list)
    return { "possible_symptoms": symptoms_list }

def possible_causes_agent(state: State) -> dict:
    """Fetch a list of possible causes for the given failure mode and equipment class using DuckDuckGo."""
    logger.info('Retrieving possible causes for failure mode: %s, equipment class: %s, symptoms: %s', state['failure_mode'], state['equipment_class'], state['possible_symptoms'][0])
    query = (
        f"{state['failure_mode']} {state['equipment_class']} {state['possible_symptoms'][0]} possible causes root causes ISO 14224"
    )
    ddg_info = duckduckgo_search.invoke(query)

    template = """
    You are acting as a maintenance technician support assistant.

    Your task is to generate a list of possible root causes for the failure mode {failure_mode} in the equipment class {equipment_class}.
    Use the web-based sources below:

    ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
    {ddg_info}

    === POSSIBLE SYMPTOMS ===
    {possible_symptoms}

    Consider the possible symptoms provided to guide your response.

    Generate a list of root causes that an operator or technician might consider in the field.
    Your answer should be only the list of causes, separated by commas, no explanations or additional text.
    """

    causes = call_model(
        template=template,
        failure_mode=state['failure_mode'],
        equipment_class=state['equipment_class'],
        possible_symptoms=', '.join(state['possible_symptoms']),
        ddg_info=ddg_info,
        model_type='reasoning',
        temperature=0.2
    )

    causes_list = causes.split('</think>')[1].strip().split(',')
    
    if causes_list:
        causes_list = [random.choice([c.strip() for c in causes_list if c.strip()])]
    logger.info('Possible causes retrieved: %s', causes_list)
    return { "possible_causes": causes_list }

def wo_description_agent(state: State) -> str:
    """Generate a work order description based on the current state."""
    logger.info('Generating work order description for failure mode: %s, equipment class: %s', state['failure_mode'], state['equipment_class'])
    # define the DuckDuckGo search query
    query = (
        f"{state['failure_mode']} AND {state['equipment_class']} AND failure effects AND causes "
        "AND spare parts AND maintainable items AND symptoms AND ISO 14224"
    )
    ddg_info = duckduckgo_search.invoke(query)
    failure_mode_info = get_failure_mode_info.invoke({
        "equipment_class": state['equipment_class'],
        "failure_mode_code": state['failure_mode_code'],
        "equipment_category": state['equipment_category']
    })

    # Load examples from examples.storage.json and transform into a dict
    examples_path = Path(__file__).parent / "examples.storage.json"
    with open(examples_path, 'r') as f:
        examples_data = json.load(f)

    # get a list of examples based on state 'failure_mode_code
    code = state['failure_mode_code']
    examples = examples_data.get(code, [])

    # randomly select up to 5 examples for the prompt
    if examples:
        selected_examples = random.sample(examples, min(5, len(examples)))
    else:
        selected_examples = []

    def mask_tags(text):
        # Patterns: XXX-XXX-XXXX, XXXXXXXXXX, XXX-XXXX, XXXXXX (letters or numbers)
        patterns = [
            r'\b[\w]{3}-[\w]{3}-[\w]{4}\b',    # XXX-XXX-XXXX
            r'\b[\w]{10}\b',                   # XXXXXXXXXX
            r'\b[\w]{3}-[\w]{4}\b',            # XXX-XXXX
            r'\b[\w]{6}\b',                    # XXXXXX
            r'\b[\w]{3}-[\w]{2}-[\w]{5}\b',    # XXX-XX-XXXXX
            r'\b[\w]{10}\b',                   # XXXXXXXXXX
        ]
        combined = '|'.join(patterns)
        return re.sub(combined, '<TAG>', text)

    # Mask tags in all selected examples
    for i, ex in enumerate(selected_examples):
        if isinstance(ex, str):
            selected_examples[i] = mask_tags(ex)
        elif isinstance(ex, dict) and 'description' in ex:
            ex['description'] = mask_tags(ex['description'])

    # Create a JSON string of selected examples in the format {'example1': example, ...}
    examples_json = json.dumps({f"example{i+1}": ex for i, ex in enumerate(selected_examples)}, ensure_ascii=False, indent=2)
    examples = examples_json

    similarity_threshold = 0.5
    sim = [0.0]
    answer = ['ND']
    max_iters = 5

    while max(sim) < similarity_threshold and max_iters > 0:
        # prepare the prompt for the model
        template = """
        You are acting as a operation assistant for an offshore oil and gas company.

        Your task is to generate a realistic, operator-style technical description for the failure mode {failure_mode} in the equipment class {equipment_class}.
        Your audience is a field technician or operator who must understand the problem in their daily routine and intepret it for action.

        Use both structured and web-based sources below:

        ==== STRUCTURED FAILURE MODE INFO ====
        {failure_mode_info}

        ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
        {ddg_info}

        === EXPERT FAILURE MODE X DESCRIPTION MATCHING ===
        {description_matching}

        === POSSIBLE SYMPTOMS ===
        {possible_symptoms}

        === POSSIBLE CAUSES ===
        {possible_causes}

        Generate a description that includes:
        - What the failure is
        - Typical causes
        - Observable symptoms
        - Maintainable items or spare parts that may be involved
        - Use the expert failure mode description, if provided, to guide the description
        - Note that sometimes the WO description may not match the failure mode perfectly, but it should be relevant and actionable. Sometimes, the WO description may be more general or focused on a specific symptom or cause.
        - Sometimes the WO description may even not mention the failure mode at all, but it should still be relevant to the failure mode and provide enough information for the technician to understand the problem.

        Style guide: 

        {examples}

        Use the examples to guide your creation, remembering that you are creating WO for {failure_mode} of {equipment_class}.

        ATTENTION: in last iterations, your answer history ({answer_history}) had similarity of {sim} with the examples, which is below the threshold of {similarity_threshold}.
        Please try to generate a more realistic, operator-style description that is similar to the examples.

        Your answer should be only the summary, no explanations or additional text. It should be a concise, short, single sentence (as similar as possible to examples) - max of 30 words
        """

        # call the model to generate the work order description
        try:
            wo_desc = call_model(
                template=template,
                failure_mode=state['failure_mode'],
                equipment_class=state['equipment_class'],
                possible_symptoms=', '.join(state['possible_symptoms']),
                possible_causes=', '.join(state['possible_causes']),
                failure_mode_info=failure_mode_info,
                description_matching=state['pass1_comments'],
                ddg_info=ddg_info,
                model_type='generate_work_order',
                temperature=1,
                examples=examples,
                sim=','.join(map(str, sim)),
                similarity_threshold=similarity_threshold,
                answer_history=','.join(map(str, answer)),
            )
        except:
            wo_desc = "ND"

        # Extract example descriptions (handle both str and dict)
        example_texts = []
        for ex in selected_examples:
            if isinstance(ex, str):
                example_texts.append(ex)
            elif isinstance(ex, dict) and 'description' in ex:
                example_texts.append(ex['description'])

        # Add the generated wo_desc to the list for vectorization
        texts = example_texts + [wo_desc]

        # Compute TF-IDF vectors
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(texts)

        # Compute cosine similarities between wo_desc and each example
        wo_desc_vec = tfidf_matrix[-1]
        example_vecs = tfidf_matrix[:-1]
        cos_sims = cosine_similarity(wo_desc_vec, example_vecs)[0]

        # Calculate average cosine similarity
        avg_cos_sim = float(cos_sims.max()) if len(cos_sims) > 0 else 0.0

        logger.info('Average cosine similarity between wo_desc and examples: %.3f', avg_cos_sim)
        logger.info('Generated work order description: %s', wo_desc)
        sim.append(avg_cos_sim)
        answer.append(wo_desc)
        logger.info('Current answer history: %s', ', '.join(answer))
        logger.info('Current similarity values: %s', ', '.join(map(str, sim)))
        max_iters -= 1

    return { "wo_desc": wo_desc }

def spare_parts_agent(state: State) -> str:
    """Generate a list of spare parts based on the current state."""
    logger.info('Generating spare parts list for failure mode: %s, equipment class: %s', state['failure_mode'], state['equipment_class'])
    query = (
        f"{state['failure_mode']} {state['equipment_class']} spare parts maintainable items replacement components ISO 14224")
    ddg_info = duckduckgo_search.invoke(query)
    
    # prepare the prompt for the model
    template = """
    You are acting as a maintenance technician support assistant.

    Your task is to generate a list of spare parts that may be needed to address the failure mode {failure_mode} in the equipment class {equipment_class} based on the work order description.
    Your audience is a field technician or operator who must understand the problem in their daily routine and intepret it for action.

    WO Description:
    {wo_desc}

    Use web-based sources below:

    ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
    {ddg_info}

    == EXPERT SPARE_PARTS list X DESCRIPTION MATCHING ==
    {description_matching}

    Generate a list of spare parts that may be needed to address the failure mode, including:
    - Part names
    - Typical causes
    - Observable symptoms
    - Maintainable items or spare parts that may be involved

    If provided, use the expert failure mode description to guide the spare parts list generation.

    Style guide:
    - use plain, realistic language - offshore operator tone (they are not engineers)
    - focus on practical, observable aspects
    - end with a 1 summary to help the planners to classify the work order (think that the oeprator does not have too much time to write a long description)
    
    Your answer should be only the list of spare parts, separated by commas, no explanations or additional text.
    """

    # call the model to generate the spare parts list
    parts = call_model(
        template=template,
        wo_desc=state['wo_desc'],
        failure_mode=state['failure_mode'],
        equipment_class=state['equipment_class'],
        description_matching=state['pass2_comments'],
        ddg_info=ddg_info,
        model_type='generate_work_order',
        temperature=0.0
    )

    # eliminate anything between <think> and </think>
    if '</think>' in parts:
        parts = parts.split('</think>', 1)[1].strip()
    else:
        parts = parts.strip()

    return { "parts": parts.split(', ') if parts else [] }

def validate_spare_parts_against_work_order_agent(state: State) -> bool:
    """Validate the spare parts against the work order description."""
    logger.info('Validating spare parts against work order for failure mode: %s, equipment class: %s', state['failure_mode'], state['equipment_class'])
    query = (
        f"Given the work order description '{state['wo_desc']}' what spare parts or maintainable items are needed typically? ISO 14224 field reports")
    ddg_info = duckduckgo_search.invoke(query)

    # prepare the prompt for the model
    template = """
    You are acting as a maintenance expert support assistant.

    Your task is to validate the spare parts list against the work order description for the failure mode {failure_mode} in the equipment class {equipment_class}.

    WO Description:
    {wo_desc}

    Spare Parts List:
    {parts}

    Use web-based sources below:

    ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
    {ddg_info}

    Validate if the spare parts list matches the work order description, including:
    - Do the spare parts seem appropriate?
        - Consider fit, purpose, typical use and consistency with the work order description
    
    Respond with: Yes, No, then justify your answer with a brief explanation. You should always start with "Yes" or "No" and then provide a brief explanation.
    """

    answer = call_model(
        template=template,
        wo_desc=state['wo_desc'],
        parts=', '.join(state['parts']),
        failure_mode=state['failure_mode'],
        equipment_class=state['equipment_class'],
        ddg_info=ddg_info,
        model_type='reasoning',
        temperature=0.0
    )

    answer = answer.split('</think>')[1].strip()

    # Check if the answer starts with "Yes" or "No"
    if answer.startswith("Yes"):
        state['pass2'] = True
        state['pass2_comments'] = 'Spare parts match confirmed.'
    else:
        state['pass2'] = False
        state['pass2_comments'] = answer

    return { "pass2": state['pass2'], "pass2_comments": state['pass2_comments'] }

def validate_work_order_against_failure_mode_agent(state: State) -> bool:
    """Validate the work order description against the failure mode."""
    logger.info('Validating work order against failure mode for failure mode: %s, equipment class: %s', state['failure_mode'], state['equipment_class'])
    query = (
        f"ISO 14224 {state['failure_mode']} {state['equipment_class']}  FMEA report"
        "effect of failure on equipment and spare parts symptoms maintainable items"
    )
    ddg_info = duckduckgo_search.invoke(query)

    # prepare the prompt for the model
    template = """
    You are acting as a maintenance expert for {equipment_category} equipment for an offshore oil and gas company.

    Your task is to validate the work order description against the failure mode {failure_mode} in the equipment class {equipment_class}.

    ==== WORK ORDER DESCRIPTION ===
    {wo_desc}

    ==== FMEA STYLE WEB KNOWLEDGE SEARCH RESULTS (ISO 14224 + Engineering) ====
    {ddg_info}

    === FAILURE MODE INFO ===
    {failure_mode} in {equipment_class} 

    Validate the work order description against the failure mode, including:
    - Does the work order description match the failure mode?
        - Consider common causes, symptoms, system effects, and maintainable items
        - Do not require a perfect match, but flag if major elements are missing or misleading
    
    Respond with: Yes, No, then justify your answer with a brief explanation. You should always start with "Yes" or "No" and then provide a brief explanation.
    """
    answer = call_model(
        template=template,
        wo_desc=state['wo_desc'],
        failure_mode=state['failure_mode'],
        equipment_class=state['equipment_class'],
        equipment_category=state['equipment_category'],
        ddg_info=ddg_info,
        model_type='reasoning',
        temperature=0.0
    )

    answer = answer.split('</think>')[1].strip()

    # Check if the answer starts with "Yes" or "No"
    if answer.startswith("Yes"):
        state['pass1'] = True
        state['pass1_comments'] = 'Match confirmed.'
    else:
        state['pass1'] = False
        state['pass1_comments'] = answer

    return { "pass1": state['pass1'], "pass1_comments": state['pass1_comments'] }
