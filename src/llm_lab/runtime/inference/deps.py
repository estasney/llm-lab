from collections.abc import AsyncIterator
from typing import Annotated

from openai import AsyncOpenAI
from pregel_redux import Depends, Scope

from llm_lab.runtime.inference.chat import ChatModel, ChatModelFactory, OpenAIChatModel
from llm_lab.runtime.inference.settings import InferenceSettings, get_inference_settings


async def get_oai_model_factory(
    settings: Annotated[InferenceSettings, Depends(get_inference_settings, scope=Scope.run)],
) -> AsyncIterator[ChatModelFactory]:
    async with AsyncOpenAI(
        base_url=f"{settings.vllm_base_url}/v1",
        api_key=settings.vllm_api_key.get_secret_value(),
        timeout=settings.vllm_request_timeout_seconds,
    ) as client:

        def create_chat_model(model: str) -> ChatModel:
            return OpenAIChatModel(client, model)

        yield create_chat_model


type ChatModelFactoryDep = Annotated[ChatModelFactory, Depends(get_oai_model_factory, scope=Scope.run)]
