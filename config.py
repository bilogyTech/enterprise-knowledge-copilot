import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    """Return the configured chat model (Gemini by default, or OpenAI)."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        return ChatGoogleGenerativeAI(model=model_name)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model_name, temperature=0)
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def get_embeddings():
    """Return the configured embedding model to convert text into vectors."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
