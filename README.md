# Resonate AI

Mood-driven symbolic music generation using a PyTorch **Music Transformer** trained on the [MAESTRO v2.0.0](https://magenta.tensorflow.org/datasets/maestro) piano MIDI dataset. Describe how you feel in natural language; the system maps that mood to musical style parameters and autoregressively generates MIDI, which is synthesized to audio for playback and evaluation.

The primary artifact is [`musicgeneration.ipynb`](musicgeneration.ipynb), a Google Colab–oriented notebook that covers environment setup, training, inference, evaluation, and an interactive mood-based UI.

---

## Features

- **Music Transformer** with relative positional encoding and relative multi-head self-attention
- **Multi-target prediction**: pitch (128-class), inter-note step, and note duration
- **Mood-to-music pipeline**: Microsoft Phi-2 LLM interpretation with keyword-based fallback
- **Style-aware generation**: calm, jazz, pop, and classical presets with tempo, density, pitch range, rhythm, and dissonance controls
- **MIDI I/O** via `pretty_midi` and audio synthesis via FluidSynth
- **Evaluation suite**: pitch-class histograms, polyphony, rhythmic patterns, KL divergence vs. reference tracks, and piano-roll visualizations
- **Interactive UI**: Jupyter `ipywidgets` in notebook environments, with CLI `input()` fallback

---

## System Architecture

```mermaid
flowchart TB
    subgraph UserLayer["User Interface"]
        UI[Jupyter Widgets / CLI Input]
        Mood[Mood Prompt Text]
    end

    subgraph MoodLayer["Mood Interpretation"]
        LLM[Microsoft Phi-2 via Transformers]
        Fallback[Keyword Mood Interpreter]
        StyleParams[Style Parameters JSON]
    end

    subgraph StyleLayer["Style Mapping"]
        Mapper[get_style_specific_parameters]
        GenParams[Temperature, Octave Range, Chord Density, etc.]
    end

    subgraph ModelLayer["Music Transformer (PyTorch)"]
        MT[MusicTransformer]
        Predict[predict_next_note]
    end

    subgraph OutputLayer["Output & Evaluation"]
        Stylized[generate_stylized_music]
        MIDI[notes_to_midi → .mid file]
        Audio[FluidSynth → WAV playback]
        Metrics[compute_all_metrics / KL comparison]
        Viz[Piano Roll & Metric Plots]
    end

    UI --> Mood
    Mood --> LLM
    LLM -->|parse failure| Fallback
    LLM --> StyleParams
    Fallback --> StyleParams
    StyleParams --> Mapper
    Mapper --> GenParams
    GenParams --> Stylized
    MT --> Predict
    Predict --> Stylized
    Stylized --> MIDI
    MIDI --> Audio
    MIDI --> Metrics
    MIDI --> Viz
```

---

## Training Pipeline Architecture

```mermaid
flowchart LR
    subgraph DataSource["Data"]
        MAESTRO[MAESTRO v2.0.0 MIDI ZIP]
        TF[TensorFlow get_file / wget]
    end

    subgraph Preprocess["Preprocessing"]
        Parse[midi_to_notes]
        DF[DataFrame: pitch, start, end, step, duration]
        Stack[Stack → train_notes tensor]
    end

    subgraph Dataset["PyTorch Dataset"]
        MD[MusicDataset]
        DL[DataLoader batch_size=64]
    end

    subgraph Train["Training Loop"]
        Model[MusicTransformer]
        Loss[CrossEntropy + MSE with positive pressure]
        Adam[Adam optimizer]
        CKPT[Checkpoints every 10 epochs]
    end

    MAESTRO --> TF
    TF --> Parse
    Parse --> DF
    DF --> Stack
    Stack --> MD
    MD --> DL
    DL --> Model
    Model --> Loss
    Loss --> Adam
    Adam --> Model
    Model --> CKPT
```

---

## Model Architecture

```mermaid
flowchart TB
    Input["Input sequence<br/>[batch, seq_len=25, 3]<br/>pitch/step/duration"]

    subgraph Embed["Embedding"]
        Linear[Linear 3 → d_model=512]
        RPE[RelativePositionalEncoding]
        Drop[Dropout]
    end

    subgraph Encoder["Transformer Encoder × 6"]
        direction TB
        RMA[RelativeMultiHeadAttention<br/>8 heads]
        LN1[LayerNorm + Residual]
        FF[Feed-Forward d_model×4]
        LN2[LayerNorm + Residual]
        RMA --> LN1 --> FF --> LN2
    end

    LastToken["Last sequence token"]

    subgraph Heads["Output Heads"]
        PitchHead[Linear → vocab_size=128]
        StepHead[Linear → 1]
        DurHead[Linear → 1]
    end

    Input --> Linear --> RPE --> Drop
    Drop --> Encoder
    Encoder --> LastToken
    LastToken --> PitchHead
    LastToken --> StepHead
    LastToken --> DurHead
```

| Component | Value |
|-----------|-------|
| Input dimension | 3 (pitch, step, duration) |
| Hidden size (`d_model`) | 512 |
| Attention heads | 8 |
| Transformer layers | 6 |
| Pitch vocabulary | 128 (MIDI notes) |
| Sequence length | 25 |
| Batch size | 64 |
| Epochs | 50 |
| Learning rate | 0.001 |
| Loss weights | pitch: 0.05, step: 1.0, duration: 1.0 |

---

## Mood-to-Music Generation Flow

```mermaid
sequenceDiagram
    participant User
    participant Interpreter as Mood Interpreter
    participant Style as Style Mapper
    participant Gen as generate_stylized_music
    participant Model as MusicTransformer
    participant MIDI as MIDI / Audio Output

    User->>Interpreter: "I want music for a party"
    alt Phi-2 available
        Interpreter->>Interpreter: LLM JSON response
    else Fallback
        Interpreter->>Interpreter: Keyword matching
    end
    Interpreter->>Style: style, tempo, density, pitch_range, ...
    Style->>Gen: temperature, weights, octave_range, chord_density
    Gen->>Gen: generate_seed_sequence
    loop num_steps (default 120)
        Gen->>Model: sliding window of 25 notes
        Model->>Gen: pitch logits, step, duration
        Gen->>Gen: sample pitch, apply chords & rhythm variation
    end
    Gen->>MIDI: DataFrame → notes_to_midi
    MIDI->>User: Play audio + metrics report
```

---

## Repository Structure

```
resonate-ai/
├── musicgeneration.ipynb   # Main notebook (training + inference + UI)
├── requirements.txt        # Python dependencies
├── .env.example            # Optional environment variables
├── .gitignore
├── LICENSE
├── CONTRIBUTING.md
├── data/                   # MAESTRO dataset (gitignored, downloaded at runtime)
├── outputs/                # Generated MIDI, plots, checkpoints (gitignored)
└── README.md
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **Python** | 3.10+ recommended (notebook tested on 3.11) |
| **GPU** | Strongly recommended for training and Phi-2 inference (CUDA) |
| **FluidSynth** | System package for MIDI → audio synthesis |
| **Disk space** | ~60 MB for MAESTRO ZIP; additional space for checkpoints and generated files |
| **RAM/VRAM** | Phi-2 (~2.7B params) needs several GB VRAM in float16 |

### Install FluidSynth

**Ubuntu / Debian / Colab:**
```bash
sudo apt install -y fluidsynth
```

**macOS:**
```bash
brew install fluid-synth
```

**Windows:**
Download from [FluidSynth releases](https://github.com/FluidSynth/fluidsynth/releases) or use WSL.

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd "resonate ai"
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run in Google Colab (recommended)

1. Upload or open `musicgeneration.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set runtime to **GPU** (T4 or better).
3. Run cells in order from top to bottom.
4. The notebook installs dependencies, downloads MAESTRO, trains the model, and launches the mood UI.

### 3. Run locally with Jupyter

```bash
jupyter notebook musicgeneration.ipynb
```

Run all cells. Training uses the first 10 MAESTRO files by default for faster iteration.

### 4. Use a pre-trained checkpoint (skip training)

If you have `music_transformer_final.pt`, load weights after initializing the model with the same hyperparameters:

```python
model = MusicTransformer(input_dim=3, d_model=512, num_heads=8, num_layers=6, vocab_size=128)
model.load_state_dict(torch.load("music_transformer_final.pt", map_location=device))
model.eval()
```

Then call `generate_music_from_mood(model, "calm evening by the lake", device=device)`.

---

## Notebook Cell Overview

| Section | Purpose |
|---------|---------|
| Dependency install | `fluidsynth`, `pyfluidsynth`, `pretty_midi`, `torch`, `streamlit`, `pyngrok`, `tensorflow` |
| Imports & seeds | Reproducibility and shared constants |
| MIDI utilities | `midi_to_notes`, `notes_to_midi`, `plot_piano_roll` |
| Model definition | `MusicDataset`, `MusicTransformer`, training and prediction helpers |
| Dataset download | MAESTRO v2.0.0 via TensorFlow or manual `wget`/`unzip` |
| Evaluation module | Statistical metrics and comparison utilities |
| Mood pipeline | Phi-2 setup, style mapping, stylized generation |
| `main()` | End-to-end train → widget/CLI mood generation → evaluation |

---

## Mood Styles & Parameters

The mood interpreter outputs a JSON object with:

| Field | Range | Description |
|-------|-------|-------------|
| `style` | calm / jazz / pop / classical | Base musical genre |
| `tempo` | 0.0 – 1.0 | Speed (0 = slow, 1 = fast) |
| `note_density` | 0.0 – 1.0 | Notes per time unit |
| `pitch_range` | 0.0 – 1.0 | Narrow vs. wide pitch span |
| `rhythm_complexity` | 0.0 – 1.0 | Simple vs. complex rhythms |
| `dissonance` | 0.0 – 1.0 | Consonant vs. dissonant harmony |

Example prompts:
- `"peaceful morning meditation"` → calm, slow tempo, low dissonance
- `"energetic party music"` → pop, high tempo and density
- `"melancholy jazz lounge"` → jazz, moderate tempo, higher dissonance

---

## Outputs

| File | Description |
|------|-------------|
| `music_transformer_epoch_*.pt` | Training checkpoints (every 10 epochs) |
| `music_transformer_final.pt` | Final model weights |
| `training_loss.png` | Loss curve plot |
| `generated_mood_music.mid` | First generated MIDI |
| `generated_mood_music_<timestamp>.mid` | Subsequent generations |
| Metric visualization PNGs | Written to the working directory by `visualize_metrics()` |

---

## Dataset License

MAESTRO is subject to its own [license](https://magenta.tensorflow.org/datasets/maestro). Do not redistribute the dataset; download it from the official source linked in the notebook.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `fluidsynth` not found | Install the system FluidSynth package (see Prerequisites) |
| CUDA out of memory | Reduce `batch_size`, `d_model`, or `num_layers`; skip Phi-2 (fallback interpreter uses no extra VRAM) |
| Phi-2 download fails | Mood generation falls back to `simple_mood_interpreter` automatically |
| No MIDI files found | Verify `data/maestro-v2.0.0/` exists or re-run the download cells |
| Widgets not showing | Run in Jupyter/Colab; use the CLI `input()` path in plain Python |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines.

---

## License

This project’s source code is released under the [MIT License](LICENSE). Third-party models (Phi-2) and datasets (MAESTRO) have their own terms.
