# Audio Extraction and Transcription Script

Automatically extracts audio from video/audio files and transcribes them using OpenAI's Whisper API.

## Prerequisites

1. **OpenAI API Key** - Get one from [OpenAI Platform](https://platform.openai.com/api-keys)
2. **FFmpeg** - Already installed in your conda environment
3. **Python packages** - Already installed: `openai`, `ffmpeg-python`, `python-dotenv`

## How to Run

1. **Set up your API key**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your OpenAI API key:

   ```
   OPENAI_API_KEY=sk-your-actual-api-key-here
   ```

2. **Add your media files**

   - Place video or audio files in the `data/` folder
   - Supports: MP4, AVI, MOV, MP3, WAV, FLAC, etc.

3. **Run the script**

   ```bash
   conda activate green-ms-survey
   python main.py
   ```

4. **Check results**
   - Transcripts saved in `transcripts/` folder
   - Creates both `.txt` and `.json` files

## Notes

- Files larger than 25MB are automatically compressed
- Cost: $0.006 per minute of audio
- Temporary files are cleaned up automatically
