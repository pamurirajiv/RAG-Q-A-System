import logging
import os
import time
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5


def load_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. "
            "Add it to your .env file: OPENROUTER_API_KEY=your_key_here"
        )

    logger.info(f"Loading LLM: {model} | temperature={temperature} | max_tokens={max_tokens}")

    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        request_timeout=60,
    )

    logger.info("LLM loaded successfully.")
    return llm


def generate_answer(
    messages: list[BaseMessage],
    llm: ChatOpenAI,
) -> dict:
    if not messages:
        raise ValueError("Messages list cannot be empty.")

    if not isinstance(messages, list):
        raise TypeError("Messages must be a list of BaseMessage objects.")

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Sending prompt to LLM (attempt {attempt}/{MAX_RETRIES})...")
            response = llm.invoke(messages)
            answer = response.content.strip()
            logger.info("Response received from LLM.")

            return {
                "answer": answer,
                "model": response.response_metadata.get("model_name", DEFAULT_MODEL),
                "input_tokens": response.usage_metadata.get("input_tokens", 0),
                "output_tokens": response.usage_metadata.get("output_tokens", 0),
                "total_tokens": response.usage_metadata.get("total_tokens", 0),
            }

        except Exception as e:
            last_error = e
            error_str = str(e)

            if "504" in error_str or "timeout" in error_str.lower() or "Provider returned error" in error_str:
                logger.warning(f"Attempt {attempt} failed with timeout/provider error: {e}")
                if attempt < MAX_RETRIES:
                    logger.info(f"Retrying in {RETRY_DELAY_SECONDS} seconds...")
                    time.sleep(RETRY_DELAY_SECONDS)
            else:
                raise

    raise RuntimeError(
        f"LLM call failed after {MAX_RETRIES} attempts. Last error: {last_error}"
    )