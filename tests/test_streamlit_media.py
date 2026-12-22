"""Regression test: Streamlit's HTTP gzip layer must serve images (st.image) correctly.

Streamlit 1.60's gzip middleware + Starlette 1.x sent image bodies without a response start,
which made every st.image return HTTP 500. This drives the middleware the Streamlit server
actually installs, with a /media/ request, so an incompatible Streamlit/Starlette pair fails here.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

middleware = pytest.importorskip("streamlit.web.server.starlette.starlette_gzip_middleware")


async def _image_app(scope: Any, receive: Any, send: Any) -> None:
    body = b"\x89PNG" + b"\x00" * 2048
    headers = [(b"content-type", b"image/png"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": 200, "headers": headers})
    await send({"type": "http.response.body", "body": body})


@pytest.mark.parametrize("accept_encoding", [b"gzip, deflate", b"identity"])
def test_gzip_middleware_serves_images(accept_encoding: bytes) -> None:
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/media/x.png",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"accept-encoding", accept_encoding)],
    }
    app = middleware.SelectiveGZipMiddleware(_image_app, minimum_size=500)
    asyncio.run(app(scope, receive, send))
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 200
    assert sent[-1]["type"] == "http.response.body"
