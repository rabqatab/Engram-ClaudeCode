from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_extraction_model: str = "gemini-3.1-flash-lite"
    gemini_judge_model: str = "gemini-3-pro"

    embedding_dimensions: int = 3072
    default_retrieval_mode: str = "hybrid"
    default_top_k: int = 10
    default_hops: int = 2
    min_edge_confidence: float = 0.5
    token_budget: int = 4000

    model_config = {"env_prefix": "AGENTIC_MEMORY_"}


settings = Settings()
