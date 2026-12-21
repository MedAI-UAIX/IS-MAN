import json
import queue


user_input_queue = queue.Queue()


def extract_json(text: str):
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except:
        return None

def normalize_agent(agent_raw: str, allowed_agents=None):
    if allowed_agents is None:
        allowed_agents = ["sonographer", "radiologist", "physician"]
    if not isinstance(agent_raw, str):
        return None
    t = agent_raw.lower()
    for ag in allowed_agents:
        if ag in t:
            return ag
    return None

class RAGRetriever:
    def __init__(
        self,
        db_path: str,
        embedding_model: str,
        collection_name: str = "thyroid_rules_structured"
    ):
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.collection_name = collection_name

        # TODO: Initialize the embedding model and vector database
        # according to your own RAG configuration.
        # Supported backends may include ChromaDB, FAISS, Milvus, etc.

    def retrieve(self, query: str, top_k: int = 3):
        # TODO: Implement similarity search using your configured
        # vector database and return a list of retrieved texts.

        raise NotImplementedError(
            "Please configure your RAG retrieval backend."
        )