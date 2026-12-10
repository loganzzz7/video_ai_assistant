import json
import os
import subprocess
from pathlib import Path
import base64

from dotenv import load_dotenv
from openai import OpenAI
from prompts import MULTIMODAL_PROMPT


# paths
PROJECT_DIR = Path(__file__).resolve().parent
VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "bfs_dfs_test_video.mp4"
AUDIO_PATH = PROJECT_DIR / "data" / "audio" / "bfs_dfs_test_video.mp3"
TRANSCRIPT_PATH = PROJECT_DIR / "data" / "transcripts" / "bfs_dfs_test_video.json"


# openai setup
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


# taking in mp4 exceeded size so covert to mp3 first
def extract_audio(video_path: Path, audio_path: Path) -> None:
    """get audio from a video as mp3"""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    audio_path.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "libmp3lame",
            "-b:a", "96k",
            str(audio_path),
        ],
        check=True,
    )
    

# transcribe
def transcribe_audio(audio_path: Path):
    """transcribe audio file w timestamp segs"""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    with open(audio_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-1",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    return transcript


def save_transcript(transcript, transcript_path: Path) -> None:
    """sv transcript in json"""
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_data = {
        "duration": transcript.duration,
        "language": transcript.language,
        "text": transcript.text,
        "segments": []
    }

    for segment in transcript.segments:
        transcript_data["segments"].append(
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            }
        )

    with open(transcript_path, "w", encoding="utf-8") as file:
        json.dump(transcript_data, file, indent=4, ensure_ascii=False)
        

def extract_frame(video_path: Path, timestamp: float, output_path: Path) -> Path:
    """extract vid frame at timestamp"""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path), "-frames:v", "1", str(output_path)], check=True)

    return output_path


def get_nearby_transcript(transcript_path: Path, timestamp: float, window: float = 15) -> str:
    """get transcript txt around a timestamp"""
    if not transcript_path.exists():
        raise FileNotFoundError(
            f"Transcript not found: {transcript_path}"
        )

    with open(transcript_path, "r", encoding="utf-8") as file:
        transcript = json.load(file)

    start_time = timestamp - window
    end_time = timestamp + window

    nearby_segments = []

    for segment in transcript["segments"]:
        if (
            segment["end"] >= start_time
            and segment["start"] <= end_time
        ):
            nearby_segments.append(segment["text"])

    return " ".join(nearby_segments)


def encode_image(image_path: Path) -> str:
    """encode an img as base64 for the multimodal model"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def answer_visual_question(question: str, timestamp: float, frame_path: Path, nearby_transcript: str) -> str:
    """answer a q using a video frame n nearby transcript"""
    base64_image = encode_image(frame_path)
    prompt = MULTIMODAL_PROMPT.format(timestamp=timestamp, question=question, transcript=nearby_transcript)

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}, {"type": "input_image", "image_url": f"data:image/jpeg;base64,{base64_image}"}]
            }
        ],
    )

    return response.output_text