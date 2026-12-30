
from langchain_ollama import ChatOllama


def get_llm(
    model_name: str = "mistral:latest",
    temperature: float = 0.2
):

    llm = ChatOllama(
        model=model_name,
        temperature=temperature
    )

    return llm
