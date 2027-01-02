import os

# before any import: the tests never call Langfuse or Modal, even on a machine that has the keys
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
for name in (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "MODAL_LLM_URL",
    "MODAL_LLM_KEY",
    "MODAL_LLM_SECRET",
):
    os.environ.pop(name, None)
