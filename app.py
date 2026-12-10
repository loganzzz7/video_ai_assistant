from pathlib import Path
from rag import load_transcript, create_chunks, chunks_to_documents, create_vector_store, answer_question
from video_processor import extract_frame, get_nearby_transcript, answer_visual_question
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "bfs_dfs_test_video.mp4"
TRANSCRIPT_PATH = PROJECT_DIR / "data" / "transcripts" / "bfs_dfs_test_video.json"
FRAME_PATH = PROJECT_DIR / "data" / "frames" / "current_frame.jpg"


# build rag sys
@st.cache_resource
def initialize_rag():
    """load transcript and init the vector store"""
    transcript = load_transcript(TRANSCRIPT_PATH)
    chunks = create_chunks(transcript["segments"])
    documents = chunks_to_documents(chunks)
    vector_store = create_vector_store(documents)

    return vector_store


st.set_page_config(page_title="YouTube_Tutor", page_icon="🎥", layout="centered")

st.title("🎥 YouTube_Tutor")

st.write(
    "Ask questions about an educational video using "
    "retrieval-augmented generation."
)


# video
if VIDEO_PATH.exists():
    st.video(str(VIDEO_PATH))
else:
    st.error(f"video not found: {VIDEO_PATH}")


# init rag
vector_store = initialize_rag()


# question types
general_tab, moment_tab = st.tabs(["💬 Ask about the video", "🎯 Ask about a specific moment"])


# general rag
with general_tab:
    st.write("Ask a question and YoutubeTutor will search the video transcript for relevant information.")

    question = st.text_input("question", placeholder="why does breadth-first search use a queue?", key="general_question")

    if st.button("ask", key="general_ask"):
        if question.strip():
            with st.spinner("searching the video..."):
                answer = answer_question(question, vector_store)

            st.subheader("answer")
            st.write(answer)
        else:
            st.warning("enter a question")


# multimodal
with moment_tab:
    st.write("Enter a timestamp and ask about what is being shown at that moment.")

    timestamp_input = st.text_input("timestamp", placeholder="8:20", key="timestamp")

    visual_question = st.text_input("question", placeholder="what is happening in the graph here?", key="visual_question")

    if st.button("analyze moment", key="visual_ask"):
        if timestamp_input.strip() and visual_question.strip():
            try:
                minutes, seconds = timestamp_input.split(":")
                timestamp = int(minutes) * 60 + int(seconds)

                extract_frame(VIDEO_PATH, timestamp, FRAME_PATH)

                nearby_transcript = get_nearby_transcript(TRANSCRIPT_PATH, timestamp)

                with st.spinner("analyzing this second"):
                    answer = answer_visual_question(visual_question, timestamp, FRAME_PATH, nearby_transcript)

                st.image(str(FRAME_PATH), caption=f"frame at {timestamp_input}")

                st.subheader("answer")
                st.write(answer)

            except ValueError:
                st.error("enter timestamp as mm:ss")
        else:
            st.warning("enter a timestamp and question")