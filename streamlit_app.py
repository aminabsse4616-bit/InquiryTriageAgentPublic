"""Root entrypoint shim so Streamlit Community Cloud can use the default main file path."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "app" / "streamlit_app.py"), run_name="__main__")
