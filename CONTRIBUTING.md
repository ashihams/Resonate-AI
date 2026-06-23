# Contributing to Resonate AI

Thank you for your interest in contributing.

## Development Setup

1. Fork and clone the repository.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Install FluidSynth on your system (see [README.md](README.md#prerequisites)).
4. Open `musicgeneration.ipynb` in Jupyter or Colab.

## Making Changes

- Keep changes focused and scoped to a single concern.
- Match the existing notebook style (clear function names, type hints where present).
- Do not commit MAESTRO data, model checkpoints (`.pt`), or generated MIDI files.
- Update `README.md` if you change architecture, dependencies, or usage.

## Pull Request Checklist

- [ ] Notebook runs without errors on a fresh environment (or document new prerequisites).
- [ ] `requirements.txt` updated if dependencies changed.
- [ ] No secrets, API keys, or large binary artifacts in the diff.
- [ ] README reflects any new features or breaking changes.

## Reporting Issues

Include:
- OS and Python version
- GPU/CUDA availability
- Steps to reproduce
- Full error traceback

## Dataset & Model Terms

- **MAESTRO**: Follow the [official dataset license](https://magenta.tensorflow.org/datasets/maestro).
- **Microsoft Phi-2**: Follow [Microsoft’s model license](https://huggingface.co/microsoft/phi-2).
