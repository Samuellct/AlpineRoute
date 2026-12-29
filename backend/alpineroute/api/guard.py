# barriere devant l'API : pas de login en local, donc seule l'app a le droit d'ecrire
# cors empeche une page tierce de lire la reponse, pas d'envoyer la requete

import logging

from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


def _refuse(status, code, text):
    return JSONResponse(status_code=status, content={"detail": text, "code": code})


class WriteGuard:
    """Refuse les ecritures d'une autre origine et les corps trop gros."""

    def __init__(self, app, origins, max_body):
        self.app = app
        self.origins = frozenset(origins)
        self.max_body = max_body

    def _foreign(self, headers):
        # sans Origin ni Sec-Fetch-Site : curl ou un script du PC, pas une page web
        origin = headers.get(b"origin")
        if origin is not None:
            return "*" not in self.origins and origin.decode("latin-1") not in self.origins
        return headers.get(b"sec-fetch-site") in (b"cross-site", b"same-site")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in SAFE_METHODS:
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if self._foreign(headers):
            logger.warning("ecriture refusee, origine %s : %s", headers.get(b"origin"), scope["path"])
            return await _refuse(403, "forbidden_origin", "Demande refusée : elle ne vient pas de l'application.")(
                scope, receive, send)

        # lu ici en entier : content-length peut manquer (chunked) ou mentir
        size = headers.get(b"content-length", b"0")
        body, more = b"", True
        too_big = not size.isdigit() or int(size) > self.max_body
        while more and not too_big:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            body += msg.get("body", b"")
            more = msg.get("more_body", False)
            too_big = len(body) > self.max_body
        if too_big:
            return await _refuse(413, "body_too_large", "Demande trop volumineuse.")(scope, receive, send)

        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await self.app(scope, replay, send)
