# Video → Audio → Transcript (Windows)

Converts every `.mp4` in a folder to audio and then transcribes it with OpenAI Whisper.

## Prereqs

1) **Python 3.10+**  
2) **ffmpeg** in PATH  
   - Install with Winget:
     ```
     winget install Gyan.FFmpeg
     ```
   - Then restart your terminal (or add FFmpeg to PATH and restart).
3) **OpenAI API key**
   - Create a `.env` file (see below).

## Setup

```powershell
cd video-transcriber
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env and paste your API key
