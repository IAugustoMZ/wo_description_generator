from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate

def get_prompt(template_str, **kwargs):
    """Create a chat prompt template with the given string and keyword arguments."""
    prompt = ChatPromptTemplate.from_template(template_str)
    return prompt.format_messages(**kwargs)

def call_model(template: str, model_type = 'reasoning', temperature: float = 0.0, **kwargs):
    """Call the Groq model with the specified template and parameters."""
    try:
        if model_type in ['reasoning', 'extract_parts']:
            model = ChatGroq(model="deepseek-r1-distill-llama-70b", temperature=temperature)
        elif model_type == 'generate_work_order':
            model = ChatGroq(model="llama-3.3-70b-versatile", temperature=temperature)
        else:
            raise ValueError("Invalid model type specified.")
        messages = get_prompt(template, **kwargs)
        return model.invoke(messages).content.strip()
    except Exception as e:
        raise RuntimeError(f"Error calling model: {e}")
    