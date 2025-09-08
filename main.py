#!/usr/bin/env python3
"""
Audio Extraction and Transcription Script

This script processes video/audio files from the 'data' folder, extracts audio,
and uses OpenAI's Whisper API to generate transcripts.

Requirements:
- OpenAI API key (set in .env file or environment variable)
- moviepy for audio extraction
- openai for Whisper API access

Usage:
    python main.py
"""

import os
import sys
from pathlib import Path
import ffmpeg
from openai import OpenAI
from dotenv import load_dotenv
import json
from datetime import datetime

# Load environment variables
load_dotenv()

class AudioTranscriber:
    def __init__(self, api_key=None):
        """Initialize the transcriber with OpenAI API key"""
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable or add it to .env file")
        
        # Check if FFmpeg is available
        if not self._check_ffmpeg():
            raise ValueError("FFmpeg not found. Please install FFmpeg on your system.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.data_folder = Path("data")
        self.output_folder = Path("transcripts")
        self.temp_audio_folder = Path("temp_audio")
        
        # Create necessary folders
        self.output_folder.mkdir(exist_ok=True)
        self.temp_audio_folder.mkdir(exist_ok=True)
        
        # Supported file extensions
        self.video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        self.audio_extensions = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma'}
    
    def _check_ffmpeg(self):
        """Check if FFmpeg is available"""
        try:
            ffmpeg.probe('dummy', v='quiet')
            return True
        except FileNotFoundError:
            return False
        except ffmpeg.Error:
            # FFmpeg exists but failed on dummy input (expected)
            return True
        except Exception:
            return False
    
    def get_media_files(self):
        """Get all media files from the data folder"""
        if not self.data_folder.exists():
            print(f"Data folder '{self.data_folder}' does not exist!")
            return []
        
        media_files = []
        for file_path in self.data_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in (self.video_extensions | self.audio_extensions):
                media_files.append(file_path)
        
        return sorted(media_files)
    
    def extract_audio(self, media_file):
        """Extract audio from video/audio file using FFmpeg"""
        print(f"Processing: {media_file.name}")
        
        audio_output = self.temp_audio_folder / f"{media_file.stem}_audio.wav"
        
        try:
            if media_file.suffix.lower() in self.video_extensions:
                print(f"  Extracting audio from video using FFmpeg...")
                # Extract audio from video file
                (
                    ffmpeg
                    .input(str(media_file))
                    .output(str(audio_output), 
                           acodec='pcm_s16le',  # 16-bit PCM
                           ac=1,                # mono
                           ar='16000')          # 16kHz sample rate (optimal for Whisper)
                    .overwrite_output()
                    .run(quiet=True)
                )
            else:
                print(f"  Converting audio file using FFmpeg...")
                # Convert audio file to the right format
                (
                    ffmpeg
                    .input(str(media_file))
                    .output(str(audio_output),
                           acodec='pcm_s16le',  # 16-bit PCM
                           ac=1,                # mono
                           ar='16000')          # 16kHz sample rate
                    .overwrite_output()
                    .run(quiet=True)
                )
            
            print(f"  Audio extracted: {audio_output.name}")
            
            # Check file size and compress if needed
            return self._check_and_compress_audio(audio_output)
            
        except ffmpeg.Error as e:
            print(f"  FFmpeg error: {e}")
            # Try to get more detailed error info
            if hasattr(e, 'stderr') and e.stderr:
                stderr_str = e.stderr.decode('utf-8') if isinstance(e.stderr, bytes) else str(e.stderr)
                print(f"  FFmpeg stderr: {stderr_str}")
            return None
        except Exception as e:
            print(f"  Error extracting audio: {str(e)}")
            return None
    
    def _check_and_compress_audio(self, audio_file):
        """Check audio file size and compress if necessary"""
        file_size = audio_file.stat().st_size
        size_mb = file_size / (1024 * 1024)
        
        if size_mb <= 25:
            return audio_file
        
        print(f"  Audio file is {size_mb:.1f}MB, compressing to meet 25MB API limit...")
        
        # Create compressed version
        compressed_file = audio_file.parent / f"{audio_file.stem}_compressed.mp3"
        
        try:
            # Compress to MP3 with lower bitrate
            (
                ffmpeg
                .input(str(audio_file))
                .output(str(compressed_file),
                       acodec='mp3',
                       audio_bitrate='64k',  # Lower bitrate for compression
                       ac=1,                 # mono
                       ar='16000')           # 16kHz sample rate
                .overwrite_output()
                .run(quiet=True)
            )
            
            # Check new size
            new_size = compressed_file.stat().st_size
            new_size_mb = new_size / (1024 * 1024)
            
            if new_size_mb <= 25:
                print(f"  Compressed to {new_size_mb:.1f}MB")
                # Remove the original large file
                audio_file.unlink()
                return compressed_file
            else:
                print(f"  Even compressed ({new_size_mb:.1f}MB) exceeds 25MB limit.")
                print(f"  Consider manually splitting this file or using a different approach.")
                return None
                
        except Exception as e:
            print(f"  Error compressing audio: {e}")
            return None
    
    def transcribe_audio(self, audio_file, original_filename):
        """Transcribe audio using OpenAI Whisper API"""
        print(f"  Transcribing audio...")
        
        try:
            with open(audio_file, "rb") as f:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["word", "segment"]
                )
            
            print(f"  Transcription completed!")
            return transcript
            
        except Exception as e:
            print(f"  Error transcribing audio: {str(e)}")
            return None
    
    def save_transcript(self, transcript, original_filename):
        """Save transcript to file"""
        if not transcript:
            return None
        
        base_name = Path(original_filename).stem
        
        # Save full JSON transcript
        json_file = self.output_folder / f"{base_name}_transcript.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(transcript.model_dump(), f, indent=2, ensure_ascii=False)
        
        # Save plain text transcript
        txt_file = self.output_folder / f"{base_name}_transcript.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(f"Transcript for: {original_filename}\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")
            f.write(transcript.text)
            
            # Add segment information if available
            if hasattr(transcript, 'segments') and transcript.segments:
                f.write("\n\n" + "=" * 50 + "\n")
                f.write("SEGMENTS WITH TIMESTAMPS:\n")
                f.write("=" * 50 + "\n\n")
                
                for segment in transcript.segments:
                    start_time = f"{int(segment.start // 60):02d}:{int(segment.start % 60):02d}"
                    end_time = f"{int(segment.end // 60):02d}:{int(segment.end % 60):02d}"
                    f.write(f"[{start_time} - {end_time}] {segment.text.strip()}\n")
        
        print(f"  Saved: {txt_file.name} and {json_file.name}")
        return txt_file, json_file
    
    def cleanup_temp_files(self):
        """Clean up temporary audio files"""
        print("Cleaning up temporary files...")
        for temp_file in self.temp_audio_folder.glob("*"):
            try:
                temp_file.unlink()
            except Exception as e:
                print(f"  Warning: Could not delete {temp_file}: {e}")
    
    def process_all_files(self):
        """Process all media files in the data folder"""
        media_files = self.get_media_files()
        
        if not media_files:
            print("No media files found in the data folder.")
            print(f"Supported formats: {', '.join(sorted(self.video_extensions | self.audio_extensions))}")
            return
        
        print(f"Found {len(media_files)} media file(s) to process:")
        for file in media_files:
            print(f"  - {file.name}")
        print()
        
        successful_transcripts = 0
        
        for media_file in media_files:
            print(f"Processing {media_file.name}...")
            
            # Extract audio
            audio_file = self.extract_audio(media_file)
            if not audio_file:
                print(f"  Skipping {media_file.name} due to audio extraction error.\n")
                continue
            
            # Transcribe audio
            transcript = self.transcribe_audio(audio_file, media_file.name)
            if not transcript:
                print(f"  Skipping {media_file.name} due to transcription error.\n")
                continue
            
            # Save transcript
            saved_files = self.save_transcript(transcript, media_file.name)
            if saved_files:
                successful_transcripts += 1
            
            print(f"  Completed processing {media_file.name}\n")
        
        # Clean up temporary files
        self.cleanup_temp_files()
        
        print(f"Processing complete! Successfully transcribed {successful_transcripts} out of {len(media_files)} files.")
        print(f"Transcripts saved in: {self.output_folder.absolute()}")


def main():
    """Main function"""
    print("Audio Extraction and Transcription Script")
    print("=" * 50)
    
    try:
        # Initialize transcriber
        transcriber = AudioTranscriber()
        
        # Process all files
        transcriber.process_all_files()
        
    except ValueError as e:
        error_msg = str(e)
        print(f"Configuration error: {error_msg}")
        
        if "OpenAI API key not found" in error_msg:
            print("\nTo fix this:")
            print("1. Get an OpenAI API key from https://platform.openai.com/api-keys")
            print("2. Create a .env file in this directory with:")
            print("   OPENAI_API_KEY=your_api_key_here")
            print("3. Or set the environment variable: export OPENAI_API_KEY=your_api_key_here")
        elif "FFmpeg not found" in error_msg:
            print("\nTo fix this:")
            print("Install FFmpeg on your system:")
            print("  macOS: brew install ffmpeg")
            print("  Ubuntu: sudo apt update && sudo apt install ffmpeg")
            print("  Windows: Download from https://ffmpeg.org/download.html")
            print("\nOr if using conda: conda install -c conda-forge ffmpeg")
        
        sys.exit(1)
        
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()