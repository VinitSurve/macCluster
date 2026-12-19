"""Project-wide version and protocol constants."""

VERSION = "0.1.0"
PROTOCOL_VERSION = "1.0"
API_PREFIX = "/api/v1"

ADMIN_TOKEN_PREFIX = "mca_"  # noqa: S105
WORKER_TOKEN_PREFIX = "mcw_"  # noqa: S105
ENROLLMENT_TOKEN_PREFIX = "mce_"  # noqa: S105

DEFAULT_COORDINATOR_PORT = 8780
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
