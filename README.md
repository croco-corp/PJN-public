# CrocoSign

A data processing pipeline for Polish Sign Language (PJM - Polski Język Migowy) video transcriptions. Validates, corrects, and segments PJM videos with their transcriptions to build datasets for machine learning.

**My parts: Matcher of length to transcription, fixing transcriptions, and some tests and part of initial scripts but unused later, the rest is Rostek's work.
**
## Features

- Multi-stage text validation (Regex + Hunspell Polish dictionary)
- AI-powered correction (Google Gemini API, Bielik LLM)
- Video-transcription synchronization
- FFmpeg-based video segmentation
- WebDataset export to HuggingFace

## System Requirements

### Hardware

**Minimum:**
- CPU: 4-core processor
- RAM: 8 GB
- Storage: 50 GB free space
- GPU: Optional (CPU-only supported)

**Recommended (GPU acceleration):**
- CPU: 8+ cores
- RAM: 16 GB+
- GPU: NVIDIA GPU with 8+ GB VRAM (RTX 3060+, CUDA 7.0+)
- Storage: 100+ GB SSD

### Software

- Python 3.12 (required)
- FFmpeg 4.0+ (with libx264)
- CUDA Toolkit 11.8+ (for GPU)
- Hunspell with Polish dictionary

## Installation

### 1. Install System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg hunspell hunspell-pl
```

**macOS:**
```bash
brew install ffmpeg hunspell
```

### 2. Python Environment

```bash
# Clone repository
git clone https://github.com/croco-corp/CrocoSign.git
cd CrocoSign

# Create and activate virtual environment (Python 3.12 required)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

**For GPU support:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 3. Create Directories

```bash
mkdir -p data/{videos,vtts_full,vtts_fixed,vtts_cutted} .logs
```

## Configuration

### Environment Variables

Create `.env` file:

```bash
# Google Gemini API Keys (comma-separated for quota rotation)
GEMINI_API_KEYS=key1,key2,key3

# Optional: HuggingFace token
HF_TOKEN=your_token
```

Get Gemini API key: [Google AI Studio](https://makersuite.google.com/app/apikey)

### Input Data

Download the dataset CSV:
```bash
wget https://huggingface.co/datasets/croco-corp/pjm-data/resolve/main/dialogs_data.csv -O data/pjm_data.csv
```

CSV format (required columns: `video_url`, `subtitle_url`):
```csv
video_id,video_url,subtitle_url,duration,speaker,dialect
example_001,https://example.com/video.mp4,https://example.com/subtitle.vtt,120.5,Speaker A,Warsaw
```

## Usage

### 1. Download Videos and Transcriptions

```python
from scripts.downloader import download_files_from_csv

# Download videos
download_files_from_csv(
    data_csv='data/pjm_data.csv',
    outdir='data/videos',
    url_column='video_url',
    file_ext='mp4'
)

# Download transcriptions
download_files_from_csv(
    data_csv='data/pjm_data.csv',
    outdir='data/vtts_full',
    url_column='subtitle_url',
    file_ext='vtt'
)
```

### 2. Text Processing Pipeline

Validates and corrects VTT transcriptions:

```python
from src.transcriptions_pipeline.text_pipeline import main as text_pipeline_main
text_pipeline_main()
```

Process:
1. Unicode normalization
2. Word validation (Regex + Hunspell)
3. AI correction (Gemini/Bielik)
4. Output to `vtts_fixed/`

### 3. Video-Transcription Synchronization

```python
from src.matcher_pipeline.match_video_length_and_transcription import main as match_main
match_main()
```

Detects and fixes timing mismatches (±0.5s tolerance).

### 4. Segmentation Pipeline

Creates WebDataset shards for HuggingFace:

```bash
python -m src.segmentation.main \
    --csv-path data/pjm_data.csv \
    --hf-repo croco-corp/pjm_segments \
    --offset-millis 100 \
    --max-workers 4 \
    --gop 2 \
    --bf 0 \
    --files-per-shard 500 \
    --loglevel INFO
```

**Key arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--csv-path` | (required) | Input CSV with video/subtitle URLs |
| `--hf-repo` | `croco-corp/pjm_segments` | HuggingFace repository |
| `--max-workers` | `4` | Parallel workers |
| `--gop` | `2` | GOP size for encoding |
| `--bf` | `0` | B-frames count |
| `--files-per-shard` | `500` | Segments per shard |
| `--start-shard` | `0` | Resume from shard number |

**Performance tuning:**
- 8 GB RAM: `--max-workers 2 --files-per-shard 250`
- 16+ GB RAM: `--max-workers 8 --files-per-shard 1000`

**Output:** WebDataset shards (`train-000000.tar`, etc.) with:
- `{id}.mp4`: Video segment
- `{id}.txt`: Transcription
- `{id}.json`: Metadata

### Complete Pipeline

```bash
python main.py  # Runs text processing + synchronization
python -m src.segmentation.main --csv-path data/pjm_data.csv
```

## Project Structure

```
CrocoSign/
├── src/
│   ├── transcriptions_pipeline/    # Text validation & correction
│   │   ├── text_pipeline.py
│   │   ├── validators.py
│   │   ├── correctors.py
│   │   └── gemini_rate_limit.py
│   ├── matcher_pipeline/           # Video-transcription sync
│   └── segmentation/               # Video segmentation
│       ├── pipeline.py
│       ├── processing.py
│       └── transfer.py
├── scripts/
│   └── downloader.py
├── data/                           # Data directories (configurable)
├── tests/
└── main.py
```

## Pipeline Architecture

```
CSV → Download → Videos + VTT
  ↓
Text Pipeline → Unicode norm → Validation → AI Correction
  ↓
Matcher → Sync video/transcription length
  ↓
Segmentation → Parse VTT → FFmpeg extract → WebDataset → HuggingFace
```

## Development

### Testing

```bash
pytest                  # All tests
pytest -m fast         # Quick tests
pytest -m integration  # Integration tests
pytest --cov=src       # With coverage
```

### Adding Validators

```python
from src.transcriptions_pipeline.interfaces import WordValidator

class CustomValidator(WordValidator):
    def validate(self, word: str) -> bool:
        return your_logic(word)
```

### Adding Correctors

```python
from src.transcriptions_pipeline.interfaces import WordCorrector

class CustomCorrector(WordCorrector):
    def correct(self, word: str, prev_sentence: str, next_sentence: str) -> str:
        return your_correction(word, prev_sentence, next_sentence)
```


## Acknowledgments

- [Google Gemini API](https://ai.google.dev/)
- [Morfeusz2](http://morfeusz.sgjp.pl/) - Polish morphological analysis
- [Hunspell](http://hunspell.github.io/)
- [FFmpeg](https://ffmpeg.org/)
- [WebDataset](https://github.com/webdataset/webdataset)
- [HuggingFace](https://huggingface.co/)
