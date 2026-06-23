"""Patch musicgeneration.ipynb paths to outputs/ and execute non-interactively."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "musicgeneration.ipynb"
OUTPUT_DIR = ROOT / "outputs"


def patch_cell_source(source: list[str]) -> list[str]:
    text = "".join(source)

    replacements = [
        (
            "_SAMPLING_RATE = 16000\n\n# Data directory setup\n",
            "_SAMPLING_RATE = 16000\n\n# Project paths\n"
            "from pathlib import Path as _Path\n"
            "import os as _os\n"
            "OUTPUT_DIR = _Path(_os.environ.get('OUTPUT_DIR', 'outputs'))\n"
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "DATA_DIR = _Path(_os.environ.get('DATA_DIR', 'data/maestro-v2.0.0'))\n\n"
            "# Data directory setup\n",
        ),
        ("data_dir = DATA_DIR", "data_dir = DATA_DIR"),
        (
            "if not data_dir.exists():\n    import tensorflow as tf  # Only used for downloading the dataset\n    tf.keras.utils.get_file(\n        'maestro-v2.0.0-midi.zip',\n        origin='https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip',\n        extract=True,\n        cache_dir='.', cache_subdir='data',\n    )",
            "if not data_dir.exists():\n    import urllib.request\n    import zipfile\n    data_dir.parent.mkdir(parents=True, exist_ok=True)\n    zip_path = data_dir.parent / 'maestro-v2.0.0-midi.zip'\n    url = 'https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip'\n    if not zip_path.exists():\n        print(f'Downloading MAESTRO from {url}...')\n        urllib.request.urlretrieve(url, zip_path)\n    print(f'Extracting {zip_path}...')\n    with zipfile.ZipFile(zip_path, 'r') as zf:\n        zf.extractall(data_dir.parent)",
        ),
        (
            "}, f'music_transformer_epoch_{epoch}.pt')",
            "}, str(OUTPUT_DIR / f'music_transformer_epoch_{epoch}.pt'))",
        ),
        (
            "        try:\n            import tensorflow as tf\n            tf.keras.utils.get_file(\n                'maestro-v2.0.0-midi.zip',\n                origin='https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip',\n                extract=True,\n                cache_dir='.', cache_subdir='data',\n            )\n        except Exception as e:\n            print(f\"Error downloading dataset: {e}\")\n            print(\"Please download the dataset manually and place it in the correct directory.\")\n            return",
            "        import urllib.request\n        import zipfile\n        DATA_DIR.parent.mkdir(parents=True, exist_ok=True)\n        zip_path = DATA_DIR.parent / 'maestro-v2.0.0-midi.zip'\n        url = 'https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip'\n        if not zip_path.exists():\n            print(f'Downloading MAESTRO from {url}...')\n            urllib.request.urlretrieve(url, zip_path)\n        print(f'Extracting {zip_path}...')\n        with zipfile.ZipFile(zip_path, 'r') as zf:\n            zf.extractall(DATA_DIR.parent)\n        data_dir = DATA_DIR",
        ),
        (
            "torch.save(model.state_dict(), 'music_transformer_final.pt')",
            "torch.save(model.state_dict(), OUTPUT_DIR / 'music_transformer_final.pt')",
        ),
        (
            "plt.savefig('training_loss.png')",
            "plt.savefig(OUTPUT_DIR / 'training_loss.png')",
        ),
        (
            "out_file = 'generated_mood_music.mid'",
            "out_file = str(OUTPUT_DIR / 'generated_mood_music.mid')",
        ),
        (
            "out_file = f'generated_mood_music_{timestamp}.mid'",
            "out_file = str(OUTPUT_DIR / f'generated_mood_music_{timestamp}.mid')",
        ),
        (
            'visualize_metrics(out_file, output_dir=".")',
            "visualize_metrics(out_file, output_dir=str(OUTPUT_DIR))",
        ),
        (
            'def visualize_metrics(midi_file: str, output_dir: str = "."):',
            'def visualize_metrics(midi_file: str, output_dir: str = "outputs"):',
        ),
        ("from google.colab import output\n", ""),
        (
            "    # Train the model\n    epochs = 50\n",
            "    # Train the model\n    epochs = int(os.environ.get('EPOCHS', '50'))\n",
        ),
        (
            "    # Try to use widgets for input if in a Jupyter environment\n",
            "    import os\n"
            "    if os.environ.get('NON_INTERACTIVE', '0') == '1':\n"
            "        mood_prompt = os.environ.get('MOOD_PROMPT', 'I want music for a party')\n"
            "        print(f\"Non-interactive run: generating music for mood '{mood_prompt}'\")\n"
            "        process_mood_and_generate(mood_prompt, model, device, filenames, True)\n"
            "        return\n\n"
            "    # Try to use widgets for input if in a Jupyter environment\n",
        ),
    ]

    for old, new in replacements:
        text = text.replace(old, new)

    # Skip Colab-only shell commands (dataset handled via tensorflow in earlier cell)
    if text.strip().startswith("!ls -lh /content/"):
        text = "# Skipped Colab shell cell; dataset is loaded via DATA_DIR\npass\n"
    if text.strip().startswith("!wget "):
        text = "# Skipped Colab wget; dataset downloaded via tensorflow get_file or DATA_DIR\npass\n"
    if text.strip().startswith("!unzip "):
        text = "# Skipped Colab unzip; dataset extracted via tensorflow get_file\npass\n"
    if text.strip().startswith("!find /content/"):
        text = "# Skipped Colab find; using DATA_DIR glob in main()\npass\n"
    if text.strip().startswith("!sudo apt install"):
        text = (
            "# System packages: install fluidsynth manually on local OS if needed\n"
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', "
            "'--upgrade', 'pyfluidsynth', 'pretty_midi', 'torch', 'tensorflow', "
            "'matplotlib', 'seaborn', 'scipy', 'pandas', 'numpy', 'ipywidgets'])\n"
        )

    return [line if line.endswith("\n") else line + "\n" for line in text.splitlines(keepends=True)] or [text]


def patch_notebook() -> None:
    with NOTEBOOK.open(encoding="utf-8") as f:
        nb = json.load(f)

    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code" and "source" in cell:
            cell["source"] = patch_cell_source(cell["source"])

    with NOTEBOOK.open("w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)

    print(f"Patched notebook: {NOTEBOOK}")


def run_notebook() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("NON_INTERACTIVE", "1")
    env.setdefault("MOOD_PROMPT", "I want music for a party")
    env.setdefault("EPOCHS", "2")  # practical local run; set EPOCHS=50 for full training
    env.setdefault("OUTPUT_DIR", str(OUTPUT_DIR))
    env.setdefault("DATA_DIR", str(ROOT / "data" / "maestro-v2.0.0"))

    out_nb = OUTPUT_DIR / "musicgeneration_executed.ipynb"
    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        str(NOTEBOOK),
        "--output",
        str(out_nb.name),
        "--output-dir",
        str(OUTPUT_DIR),
        "--ExecutePreprocessor.timeout=7200",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT, env=env)


if __name__ == "__main__":
    patch_notebook()
    raise SystemExit(run_notebook())
