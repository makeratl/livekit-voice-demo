"""Token endpoint + static host for the browser client.

GET /api/token  -> {"url": ..., "token": ...} for a fresh room. The agent worker is
automatically dispatched into every new room on the self-hosted server.
Everything else is served from web/dist (run `npm run build` in web/ first), or use
`npm run dev` in web/, which proxies /api here.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

load_dotenv()
DIST = Path(__file__).parent / "web" / "dist"


async def token(req: web.Request) -> web.Response:
    # ?room=name joins an existing room (e.g. to watch scripts/sim_caller.py --room name)
    room = req.query.get("room") or f"orb-{secrets.token_hex(3)}"
    identity = f"visitor-{secrets.token_hex(3)}"
    jwt = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_name("Visitor")
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )
    # The browser talks to the server directly; 127.0.0.1 vs localhost matters for some browsers' mic policy.
    url = os.getenv("LIVEKIT_PUBLIC_URL", os.environ["LIVEKIT_URL"])
    return web.json_response({"url": url, "token": jwt, "room": room})


async def index(_req: web.Request) -> web.FileResponse:
    return web.FileResponse(DIST / "index.html")


def main() -> None:
    # Browsers send every cookie set on "localhost" by any local dev app, which can push the
    # Cookie header past aiohttp's 8 KB default and fail the request before it reaches us.
    app = web.Application(handler_args={"max_field_size": 64 * 1024, "max_line_size": 64 * 1024})
    app.router.add_get("/api/token", token)
    if DIST.exists():
        app.router.add_get("/", index)
        app.router.add_static("/", DIST)
    port = int(os.getenv("PORT", "8787"))
    print(f"orb web: http://localhost:{port}")
    web.run_app(app, host="127.0.0.1", port=port, print=None)


if __name__ == "__main__":
    main()
