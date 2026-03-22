from pydantic import Field

from ._base import LLMBase


class LLMText(LLMBase):
    text: str = Field(..., description="A simple response message")
