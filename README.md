# YouTube_Tutor
For my project, I made a multimodal AI assistant for educational YouTube videos. Users can ask questions about a video and get answers grounded in the video context via transcript. They can also ask about a specific frame and the answer uses both the transcript and the given frame.

I built this project because of a pain point I had experienced when I first started in CS. I found that I sometimes had to screenshot a picture of the part I didn't understand in a YouTube video and ask an AI model about it by manually to fully grasp the content. This project converts that whole process into one application.

## Features
This application has two question modes.

### 1. Ask About the Video:
Users can ask general questions about the video.

The transcript is split into timestamped chunks, converted into embeddings, and stored in a FAISS vector database. When the user asks a question, the most relevant transcript sections are retrieved and given to the language model as context.

The model then generates an answer grounded in the retrieved transcript and provides the relevant timestamp.

### 2. Ask About a Specific Moment:
Users can enter a timestamp and ask about what is being shown at that moment.

The video frame at that timestamp and the nearby transcript gets extracted. Both are sent to a multimodal model, so it can use what's shown and what's said together.

This is useful for educational content involving graphs, diagrams, equations, or other visual explanations.

## Architecture
```
Video
  |
  + -> Audio -> Whisper -> Timestamped Transcript
  |                              |
  |                              v
  |                         Transcript Chunks
  |                              |
  |                         Embeddings + FAISS
  |                              |
  |                         Relevant Context
  |                              |
  |                              v
  |                         LLM Answer
  |
  + -> Timestamp -> Video Frame
                       +
                 Nearby Transcript
                       |
                       v
                Multimodal LLM
                       |
                       v
                     Answer
```

## Generative AI Techniques
- Retrieval-Augmented Generation (RAG)
- Embeddings and vector similarity search
- LangChain
- FAISS
- Prompt engineering
- Multimodal language models
- Whisper speech-to-text
- Streamlit

## Prompt Engineering
The prompts instruct the model to answer using only evidence from the video.

The model is told not to make up information the video doesn't support, and to say when there isn't enough evidence to answer a question.

Answers to the general questions asked also include timestamps so the user can check the answer against the original video.

## Design Decisions
### RAG Instead over Fine-Tuning
I considered fine-tuning but decided RAG was a better fit because the knowledge source changes for every video. With RAG, the application can use new video content whereas fine-tuning would require re-training the model upon receiving a new video.

### Audio Extraction
I first tried to use the original MP4 video for transcription but found that it exceeded the API file size limit since it was a MP4. So, I used FFmpeg to convert the MP4 file to MP3 before sending it to Whisper--OpenAI's text to speech model I used for generating the transcript.

### Timestamp-Based Visual Context
Rather than creating embeddings for every video frame, I made it so that the user provides a timestamp. Then the app extracts the frame at that moment and combines it with the nearby transcript. This keeps the multimodal pipeline simple while still allowing questions about visual content.

## Limitations
- Transcription errors can affect answers
- Retrieval might not always find the best transcript section
- One frame might not capture an entire visual explanation

## Stack
- Python
- Streamlit
- OpenAI API
- Whisper
- LangChain
- FAISS
- FFmpeg

## Project Structure
```
video_ai_assistant/
├── app.py
├── prompts.py
├── rag.py
├── video_processor.py
├── requirements.txt
├── README.md
└── data/
    ├── audio/
    ├── frames/
    ├── transcripts/
    └── videos/
```

## Setup
Install the dependencies:
```bash
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=your_api_key
```

FFmpeg must also be installed.

Run the application:
```bash
streamlit run app.py
```