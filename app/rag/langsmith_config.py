import logging
import os

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def setup_langsmith() -> bool:
    api_key = os.getenv("LANGCHAIN_API_KEY")
    tracing_enabled = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    project = os.getenv("LANGCHAIN_PROJECT", "rag-project")
    endpoint = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

    if not tracing_enabled:
        logger.warning("LangSmith tracing is disabled. Set LANGCHAIN_TRACING_V2=true to enable.")
        return False

    if not api_key:
        logger.warning(
            "LANGCHAIN_API_KEY is not set. Tracing will not work. "
            "Add it to your .env file."
        )
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_ENDPOINT"] = endpoint

    logger.info(f"LangSmith tracing enabled. Project: '{project}' | Endpoint: {endpoint}")
    return True


def verify_langsmith_connection() -> bool:
    api_key = os.getenv("LANGCHAIN_API_KEY")

    if not api_key:
        logger.error("Cannot verify LangSmith connection: LANGCHAIN_API_KEY is missing.")
        return False

    try:
        client = Client(api_key=api_key)
        projects = list(client.list_projects())
        logger.info(f"LangSmith connection verified. Projects visible: {len(projects)}")
        return True
    except Exception as e:
        logger.error(f"LangSmith connection failed: {e}")
        return False


def get_langsmith_client() -> Client:
    api_key = os.getenv("LANGCHAIN_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "LANGCHAIN_API_KEY is not set. Add it to your .env file."
        )

    return Client(api_key=api_key)


def get_trace_url(run_id: str) -> str:
    project = os.getenv("LANGCHAIN_PROJECT", "rag-project")
    return f"https://smith.langchain.com/projects/{project}/runs/{run_id}"