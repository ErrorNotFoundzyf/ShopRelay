"""Start the local storefront demo with a fresh database and offline providers."""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

import uvicorn
from pydantic import SecretStr

from app.config.settings import Settings
from app.main import create_app
from app.repositories.db import create_engine, create_session_factory, init_schema
from app.services.seed import seed_headphone_data


async def seed(settings: Settings) -> None:
    """Create the schema and load the synthetic headphone orders."""
    engine = create_engine(settings)
    try:
        await init_schema(engine)
        factory = create_session_factory(engine)
        async with factory.begin() as session:
            await seed_headphone_data(session)
    finally:
        await engine.dispose()


def main() -> None:
    """Serve the demo on loopback, including the Web UI if it has been built."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    database = Path("data/local") / f"demo-{uuid4().hex}.db"
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///./{database.as_posix()}",
        knowledge_profile="headphones_v1",
        demo_user_id="u_demo",
        chat_api_tokens={},
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        embedding_base_url="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        embedding_dim=64,
        unstructured_enabled=False,
        redis_url="",
        qdrant_url="",
        mcp_enabled=False,
        admin_api_token=SecretStr(""),
    )
    asyncio.run(seed(settings))
    print(f"Isolated offline demo database: {database}", flush=True)
    uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
