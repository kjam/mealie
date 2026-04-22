from typing import Any

from pydantic import AliasChoices, Field, RootModel, field_validator

from mealie.core.root_logger import get_logger

from ._base import LLMBase

logger = get_logger()


class RecipeIngredient(LLMBase):
    quantity: float | None = Field(
        0,
        description=(
            "The numerical quantity as a whole number or float. "
            "Convert fractions to floats e.g. 1/2 -> 0.5. "
            "Put non-numerical measurements in the notes (e.g. 'to taste')"
        ),
    )
    unit: str | None = Field(
        None,
        description="The unit of measurement, e.g., 'cups', 'lbs', 'teaspoons'.",
    )
    food: str | None = Field(
        None,
        alias=AliasChoices("name", "food"),
        description="The ingredient itself, e.g., 'onions' or 'chicken breast'.",
    )
    note: str | None = Field(
        None,
        alias="description",
        description=(
            "Preparation details, e.g., 'chopped', 'drained', 'peeled and minced'. "
            "If there are any elements you're not sure about, put them here."
        ),
    )

    @field_validator("quantity", mode="before")
    def coerce_str_float(cls, v: Any) -> Any:
        from mealie.services.scraper.cleaner import clean_float

        if isinstance(v, str):
            try:
                return float(v)
            except Exception:
                try:
                    if "/" in v and " " in v:
                        int_part, float_part = v.split(" ")[:2]
                        decimal_part = clean_float(float_part)
                        return int(int_part) + decimal_part
                    elif "/" in v:
                        return clean_float(v)
                    else:
                        # TODO: might want to handle things like "to taste here"
                        return 0
                except Exception as e:
                    logger.error(e)
                    return 0
        return v or 0


class RecipeIngredients(RootModel):
    root: list[RecipeIngredient]
