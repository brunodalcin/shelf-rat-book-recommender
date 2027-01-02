import os

# before any import: the tests never send anything to Langfuse, even on a machine that has the keys
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
    os.environ.pop(name, None)
