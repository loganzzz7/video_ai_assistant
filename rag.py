import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from prompts import RAG_PROMPT

load_dotenv()


PROJECT_DIR = Path(__file__).resolve().parent
TRANSCRIPT_PATH = PROJECT_DIR / "data" / "transcripts" / "bfs_dfs_test_video.json"


def load_transcript(transcript_path: Path) -> dict:
    """load transcript json"""
    if not transcript_path.exists():
        raise FileNotFoundError(
            f"Transcript not found: {transcript_path}"
        )

    with open(transcript_path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_chunks(segments: list[dict], segments_per_chunk: int = 5) -> list[dict]:
    """join segs into larger rag chunks"""
    chunks = []

    for i in range(0, len(segments), segments_per_chunk):
        group = segments[i:i + segments_per_chunk]
        chunk = {
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "text": " ".join(segment["text"] for segment in group)
        }
        chunks.append(chunk)

    return chunks


def chunks_to_documents(chunks: list[dict]) -> list[Document]:
    """convert transcript chunks into LangChain docs"""
    documents = []

    for chunk in chunks:
        document = Document(
            page_content=chunk["text"],
            metadata={
                "start": chunk["start"],
                "end": chunk["end"],
            },
        )
        documents.append(document)

    return documents


def create_vector_store(documents: list[Document]) -> FAISS:
    """embed transcript chunks n store them in faiss"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(documents, embeddings)

    return vector_store


def answer_question(query: str, vector_store: FAISS, k: int = 3) -> str:
    """answer question using retrieved transcript context"""
    results = vector_store.similarity_search(query, k=k)
    context_parts = []

    for result in results:
        start = result.metadata["start"]
        end = result.metadata["end"]

        start_time = format_timestamp(start)
        end_time = format_timestamp(end)

        context_parts.append(
            f"[{start_time} - {end_time}]\n"
            f"{result.page_content}"
        )

    context = "\n\n".join(context_parts)
    prompt = RAG_PROMPT.format(question=query, context=context)
    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    response = model.invoke(prompt)

    return response.content


def format_timestamp(seconds: float) -> str:
    """convert to mm:ss fmt"""
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)

    return f"{minutes}:{remaining_seconds:02d}"


if __name__ == "__main__":
    transcript = load_transcript(TRANSCRIPT_PATH)
    chunks = create_chunks(transcript["segments"])
    documents = chunks_to_documents(chunks)
    vector_store = create_vector_store(documents)
    query = "What data structure is used for breadth-first search?"
    answer = answer_question(query, vector_store)

    print(f"\nQuestion: {query}")
    print(f"\nAnswer:\n{answer}")