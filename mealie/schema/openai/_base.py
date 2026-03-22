import json
import re
from typing import Self

from pydantic import BaseModel

from mealie.core.root_logger import get_logger

RE_NULLS = re.compile(r"[\x00\u0000]|\\u0000")

logger = get_logger()


class LLMBase(BaseModel):
    """
    Base class for OpenAI structured output schemas. These models are passed
    to OpenAI's response_format parameter with strict schema validation.
    """

    __doc__ = ""  # we don't want to include the docstring in the JSON schema

    @classmethod
    def _preprocess_response(cls, response: str | None) -> str:
        if not response:
            return ""

        response = re.sub(RE_NULLS, "", response)
        response = response.replace("`", "").replace("null", '""').lstrip("json")
        return response

    @classmethod
    def _process_response(cls, response: str) -> Self:
        try:
            if isinstance(response, str):
                json_response = json.loads(response)
                if "@graph" in json_response.keys():
                    json_response = json_response.get("@graph")[0]  # TODO move to parser part
                logger.debug(cls.model_validate(json_response))
                return cls.model_validate(json_response)
            elif isinstance(response, list) or isinstance(response, dict):
                return cls.model_validate(response)
        except Exception as e:
            logger.debug(e)
            logger.debug(f"Failed to parse OpenAI response as {cls}. Response: {response}")
            raise

    @classmethod
    def parse_openai_response(cls, response: str | None) -> Self:
        """
        Parse the OpenAI response into a class instance.
        """

        response = cls._preprocess_response(response)
        return cls._process_response(response)
