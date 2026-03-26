import re

from pydantic import AliasChoices, Field, field_validator, model_validator

from ._base import LLMBase
from .recipe_ingredient import RecipeIngredient


def normalize_key(key: str) -> str:
    """Convert any case variant to snake_case."""
    # Handle kebab-case
    key = key.replace("-", "_")
    # Handle camelCase / PascalCase → snake_case
    key = re.sub(r"([A-Z])", r"_\1", key).lower()
    # Clean up leading underscores and doubles
    key = re.sub(r"_+", "_", key).strip("_")

    if "recipe" in key and key != "recipe_yield":
        key = key.replace("recipe_", "")

    if key == "ingredient":
        key = "ingredients"

    return key


class RecipeInstruction(LLMBase):
    text: str = Field(
        ...,
        description=(
            "One instruction step. Do not include numeric prefixes like '1.' or 'Step 1', "
            "but do include word-based prefixes like 'First' or 'Second'."
        ),
    )


class RecipeNotes(LLMBase):
    text: str = Field(
        ...,
        description="The note content, such as tips, variations, or preparation advice.",
    )


class LLMRecipe(LLMBase):
    name: str = Field(
        ...,
        validation_alias=AliasChoices("name", "title", "headline"),
        description="Recipe name or title. Make your best guess if not obvious.",
    )

    image: str | None = Field(
        None,
        description="A URL to the recipe main image.",
    )

    org_url: str | None = Field(
        None,
        alias="url",
        description="A URL to the recipe.",
    )

    description: str | None = Field(
        None,
        description="A brief description of the recipe in a few words or sentences.",
    )

    recipe_yield: str | None = Field(
        None,
        description="Recipe yield, e.g., '12 cookies' or '4 servings'.",
    )

    total_time: str | None = Field(
        None,
        description=("Total time as text (e.g., '1 hour 30 minutes'). Use if there is no separate prep or cook time."),
    )

    prep_time: str | None = Field(
        None,
        description="Prep time as text, e.g., '30 minutes'. Do not duplicate total_time.",
    )

    perform_time: str | None = Field(
        None,
        description="Cook/perform time as text, e.g., '1 hour'. Do not duplicate total_time.",
    )

    ingredients: list[RecipeIngredient] | list[str] = Field(
        default_factory=list,
        description="List of ingredients in order.",
    )

    instructions: list[str] = Field(
        default_factory=list,
        description=(
            "List of instruction steps in order."
            "Each item in the list is one instruction step. "
            "Do not include numeric prefixes like '1.' or 'Step 1', "
            "but do include word-based prefixes like 'First' or 'Second'."
        ),
    )

    notes: list[str] = Field(
        default_factory=list,
        description="List of notes, cooking tips, or substitutions and variations.",
    )

    categories: list[str] = Field(
        default_factory=list,
        description="List of recipe categories.",
    )

    tags: list[str] = Field(
        default_factory=list,
        alias=AliasChoices("keywords", "tags"),
        description="List of recipe tags, such as simple, easy, one-pot, date-night, etc.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_keys(cls, data: dict) -> dict:
        return {normalize_key(k): v for k, v in data.items()}

    @field_validator("image", mode="before")
    @classmethod
    def parse_image(cls, v):
        if isinstance(v, list) and len(v) > 0:
            return v[0]
        elif not v:
            v = ""
        return v

    @field_validator("tags", mode="before")
    @classmethod
    def parse_tags(cls, v):
        if isinstance(v, str):
            return [item.strip().lower() for item in v.split(",")]
        return [item.lower() for item in v]

    @field_validator("instructions", mode="before")
    @classmethod
    def parse_instructions(cls, v):
        if isinstance(v, dict):
            if "text" in v.keys():
                return v.get("text")

        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
            return [item.get("text") for item in v]
        return v

    def get_ingredients(self):
        from mealie.schema.recipe.recipe_ingredient import RecipeIngredient as RI

        ingredient_list = []
        for ingredient in self.ingredients:
            if isinstance(ingredient, RecipeIngredient):
                ingredient = RI(
                    quantity=ingredient.quantity, unit=ingredient.unit, food=ingredient.food, note=ingredient.note
                )
                ingredient_list.append(ingredient)
            elif isinstance(ingredient, str):
                ingredient_list.append(ingredient)
        return ingredient_list

    def to_recipe(self):
        from mealie.schema.recipe.recipe import Recipe, RecipeNote, create_recipe_slug
        from mealie.schema.recipe.recipe_step import RecipeStep

        ingredients = self.get_ingredients()
        return Recipe(
            name=self.name,
            slug=create_recipe_slug(self.name),
            image=self.image,
            org_url=self.org_url,
            description=self.description,
            recipe_yield=self.recipe_yield,
            total_time=self.total_time,
            prep_time=self.prep_time,
            perform_time=self.perform_time,
            recipe_ingredient=ingredients,
            recipe_instructions=[RecipeStep(title="", text=instruction) for instruction in self.instructions],
            notes=[RecipeNote(title="", text=note) for note in self.notes],
        )
