from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PERSONAS_DIR = Path(__file__).resolve().parents[2] / "personas"
DEFAULT_PERSONA_ID = "personal-research-analyst"


@dataclass(frozen=True, slots=True)
class Persona:
    id: str
    name: str
    prompt: str


def list_personas() -> list[Persona]:
    personas = []
    for path in PERSONAS_DIR.glob("*.md"):
        name = path.stem
        persona_id = name.lower().replace(" ", "-")
        personas.append(Persona(persona_id, name, path.read_text(encoding="utf-8")))
    return sorted(personas, key=lambda persona: (persona.name.casefold(), persona.name))


def get_persona(persona_id: str) -> Persona | None:
    return next((persona for persona in list_personas() if persona.id == persona_id), None)
