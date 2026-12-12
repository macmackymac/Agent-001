from fastapi import APIRouter, Request

from backend.agent.personas import DEFAULT_PERSONA_ID, list_personas

router = APIRouter()


@router.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": "2.0.0"}


@router.get("/api/options")
async def options(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    return {
        "personas": [{"id": persona.id, "name": persona.name} for persona in list_personas()],
        "default_persona": DEFAULT_PERSONA_ID,
        "features": {
            "google": settings.google_configured,
            "save_to_vault": settings.save_to_vault_configured,
        },
    }
