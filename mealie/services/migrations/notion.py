"""
Notion Markdown Migrator for Mealie

This script reads exported Notion markdown files and imports them into Mealie
by sending the content to the Mealie-Settings LLM endpoint for parsing.
"""

import asyncio
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI
from slugify import slugify

from mealie.core import root_logger
from mealie.core.config import get_app_settings
from mealie.schema.openai.recipe import LLMRecipe
from mealie.schema.reports.reports import ReportEntryCreate
from mealie.services.migrations._migration_base import BaseMigrator
from mealie.services.parser_services._base import DataMatcher

settings = get_app_settings()
logger = root_logger.get_logger()

LLM_BASE_URL = settings.OPENAI_BASE_URL
LLM_MODEL = settings.OPENAI_MODEL


def extract_recipe_name_from_markdown(markdown_text: str) -> str:
    """
    Extract the recipe name from the first # heading line in markdown.

    Notion exports have the recipe name as the first line starting with '# '.
    """
    for line in markdown_text.split("\n"):
        if line.startswith("# "):
            # Remove the '# ' prefix and strip whitespace
            return line[2:].strip()
    return ""


@dataclass
class NotionFile:
    """Represents a single Notion markdown file with its recipe data and optional image."""

    name: str
    recipe_name: str
    recipe: dict
    image: Path | None = None

    @property
    def slug(self):
        return slugify(self.recipe_name)


def find_notion_files(base_dir: Path) -> dict[str, NotionFile]:
    """
    Find all Notion markdown files in the base directory.

    Handles both cases:
    1. Files directly in the base directory (e.g., Umami Recipes/*.md)
    2. Files in subdirectories (e.g., Umami Recipes/Recipe Name/*.md)

    Returns a dict mapping slug -> NotionFile
    """
    notion_files = {}

    # Find all .md files recursively
    md_files = list(base_dir.glob("**/*.md"))

    for md_file in md_files:
        # Skip hidden files and files in hidden directories
        if md_file.name.startswith("."):
            continue

        try:
            with open(md_file) as f:
                recipe_text = f.read()
        except Exception as e:
            logger.error(f"Error reading {md_file}: {e}")
            continue

        image_file = None
        name_prefix = md_file.stem

        # TODO: There's got to be a better way to do this.
        folder_name = " ".join(name_prefix.split(" ")[:-1])[:50]
        image_files = [f for f in base_dir.glob(f"**/{folder_name}*/*") if f.suffix.lower() in (".jpg", ".jpeg")]
        if len(image_files) > 0:
            image_file = image_files[0]
            logger.debug(f"Image found: {image_file}")

        # Extract recipe name from markdown (first # heading)
        recipe_name = extract_recipe_name_from_markdown(recipe_text)

        notion_file = NotionFile(
            name=md_file.name, recipe_name=recipe_name, recipe={"markdown": recipe_text}, image=image_file
        )

        # Use slug as key - if duplicate, skip (or you could handle differently)
        if notion_file.slug not in notion_files:
            notion_files[notion_file.slug] = notion_file
        else:
            logger.debug(f"Skipping duplicate slug: {notion_file.slug} (from {md_file.name})")

    return notion_files


async def parse_with_llm(markdown_text: str) -> LLMRecipe | None:
    """
    Send markdown content to the custom LLM endpoint and parse the response.

    Returns an LLMRecipe object which has a .to_recipe() method to convert
    to a Mealie Recipe object.
    """
    try:
        client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key="not-required",  # Your endpoint may not require authentication
        )

        prompt = """
You are a recipe parsing assistant. Parse the following Notion recipe export into a structured JSON format.

Return ONLY valid JSON with this exact structure. Use the field names: name, description, recipe_yield,
total_time, prep_time, perform_time, ingredients, instructions, notes, categories, tags, url.

Rules:
- Extract ingredients as a list of nested JSON. Each ingredient has a food, unit, quantity and note.
- For each ingredient, food is the name of the ingredient, quantity is the amount (a number),
  unit is the measurement, like cups or grams.
- If there are no notes for an ingredient, leave the note field blank.
- Extract instructions as a simple list of strings (one step per item)
- Look for potential ingredients in the full text because it might have been parsed originally improperly.
- Extract tags from the Tags: line at the top if present
- Extract URL from the URL: line at the top if present (use 'url' field)
- Extract recipe_yield if present (e.g., "4 servings")
- If a field cannot be determined, omit it or use empty array for lists"""

        response = client.chat.completions.parse(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": markdown_text}],
            response_format=LLMRecipe,
        )

        content = response.choices[0].message.content

        if isinstance(content, str):
            if "`" in content[:10]:
                content = content.lstrip("`").rstrip("`")
            if "json" in content[:10]:
                content = content.lstrip("json")
        parsed = LLMRecipe.parse_openai_response(content)
        logger.debug("--- POST PARSED ---")
        logger.debug(parsed)

        # Parse the response using the LLMRecipe schema
        return parsed
        # return LLMRecipe.model_validate_json(parsed)

    except Exception as e:
        logger.error(f"LLM error: {e}")
        return None


class NotionMigrator(BaseMigrator):
    """
    Migrator for Notion recipe exports.

    This migrator:
    1. Reads markdown files from a folder structure (each recipe in its own subfolder)
    2. Sends each recipe's markdown content to an LLM endpoint for parsing
    3. Cleans and validates the parsed recipe data
    4. Imports recipes into Mealie database
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.name = "notion"
        self.source_dir = kwargs.get("source_dir")  # Path to the folder containing recipe subfolders
        self.matcher = DataMatcher(self.db, food_fuzzy_match_threshold=80, unit_fuzzy_match_threshold=90)

    def skip_duplicates(self, url: str) -> bool:
        existing = self.db.recipes.url_exists(url)
        if existing:
            self.logger.debug(f"Skipping duplicate recipe from URL: {url}")
            self.report_entries.append(
                ReportEntryCreate(
                    report_id=self.report_id,
                    success=False,
                    message="Skipping duplicate: URL already exists",
                    exception="Dupe",
                )
            )
            return True
        return False

    def _migrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Extract ZIP archive
            with zipfile.ZipFile(self.archive) as zip_file:
                zip_file.extractall(tmpdir)

            # Get the base directory (handles __MACOSX case like Tandoor does)
            base_dir = self.get_zip_base_path(Path(tmpdir))

            if not base_dir.exists():
                raise ValueError(f"Extracted directory does not exist: {base_dir}")

            # Find all Notion markdown files (handles both folder-based and flat structures)
            notion_files = find_notion_files(base_dir)
            missing_units, missing_foods = [], []

            self.logger.debug(f"Found {len(notion_files)} Notion recipe files in {base_dir}")

            # Process all recipes with LLM parsing
            all_recipes = []
            for slug, notion_file in notion_files.items():
                self.logger.debug(f"parsing {slug}")
                try:
                    # Parse markdown with LLM
                    markdown_text = notion_file.recipe.get("markdown", "")
                    if not markdown_text:
                        raise ValueError("No markdown content found")

                    matches = re.findall(r"^URL:\s+(https?://\S+)", markdown_text, re.MULTILINE)
                    self.logger.debug(matches)

                    if len(matches) > 0:
                        parsed_url = urlsplit(matches[0])  # TODO: do we need to do more?

                        existing = self.skip_duplicates(parsed_url.geturl())
                        if existing:
                            continue

                    self.logger.debug(f"Sending {notion_file.name} to LLM for parsing...")
                    llm_recipe = asyncio.run(parse_with_llm(markdown_text))

                    if not llm_recipe:
                        self.logger.error("LLM failed to parse recipe")
                        raise ValueError("LLM failed to parse recipe")

                    # Check for duplicate via URL after parsing
                    if llm_recipe.org_url:
                        self.logger.debug(f"checking url for duplicate {llm_recipe.org_url}")
                        existing = self.skip_duplicates(llm_recipe.org_url)
                        if existing:
                            continue

                    for ingredient in llm_recipe.ingredients:
                        try:
                            matched_unit = self.matcher.find_unit_match(ingredient.unit) if ingredient.unit else None
                            matched_food = self.matcher.find_food_match(ingredient.food) if ingredient.food else None

                            if matched_unit and matched_food:
                                ingredient.unit = matched_unit
                                ingredient.food = matched_food
                            else:
                                if not matched_food and ingredient.food:
                                    missing_foods.append(ingredient.food)
                                if not matched_unit and ingredient.unit:
                                    missing_units.append(ingredient.unit)
                                # preserve everything as a readable note, null out structured fields
                                raw_parts = [
                                    str(ingredient.quantity) if ingredient.quantity else "",
                                    ingredient.unit or "",
                                    ingredient.food or "",
                                    ingredient.note or "",
                                ]
                                ingredient.note = " ".join(p for p in raw_parts if p).strip()
                                ingredient.quantity = None
                                ingredient.unit = None
                                ingredient.food = None

                        except Exception as e:
                            self.logger.error(f"Error matching ingredient '{ingredient}': {e}")

                    # Convert LLMRecipe to Mealie Recipe using the built-in to_recipe() method
                    recipe = llm_recipe.to_recipe()
                    all_recipes.append(recipe)

                except Exception as e:
                    self.logger.exception(e)
                    self.report_entries.append(
                        ReportEntryCreate(
                            report_id=self.report_id,
                            success=False,
                            message=f"Failed to import {notion_file.name}",
                            exception=f"{e.__class__.__name__}: {e}",
                        )
                    )

            # Import all recipes to database
            all_statuses = self.import_recipes_to_database(all_recipes)
            self.logger.debug(f"Missing Foods: {missing_foods}")
            self.logger.debug(f"Missing Units: {missing_units}")

            # Import images for successfully imported recipes
            self.logger.debug(all_statuses)
            for slug, recipe_id, status in all_statuses:
                if status:
                    notion_file = notion_files.get(slug)
                    if notion_file and notion_file.image:
                        self.logger.debug(f"importing image for {recipe_id} {notion_file.image}")
                        self.import_image(slug, notion_file.image, recipe_id)
