"""Verify Supabase access tokens and extract the authenticated user's ID."""

import os
from functools import lru_cache
from uuid import UUID


class AuthConfigurationError(RuntimeError):
    """Raised when the backend cannot verify tokens with its configured keys."""


class InvalidAccessToken(ValueError):
    """Raised when an access token is invalid or does not identify a user."""


@lru_cache(maxsize=4)
def _jwks_client(url):
    import jwt

    return jwt.PyJWKClient(url, timeout=5, cache_keys=True)


def verify_supabase_access_token(token):
    """Validate a Supabase JWT using JWKS or the legacy HS256 signing secret."""
    import jwt

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise InvalidAccessToken("Invalid bearer token.") from exc

    algorithm = header.get("alg")
    issuer = os.getenv("SUPABASE_JWT_ISSUER", "").strip()
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    if not issuer and supabase_url:
        issuer = f"{supabase_url}/auth/v1"
    if not issuer:
        raise AuthConfigurationError("SUPABASE_URL or SUPABASE_JWT_ISSUER is required.")

    audience = os.getenv("SUPABASE_JWT_AUDIENCE", "authenticated").strip()
    if not audience:
        raise AuthConfigurationError("SUPABASE_JWT_AUDIENCE cannot be empty.")

    if algorithm == "HS256":
        secret = os.getenv("SUPABASE_JWT_SECRET", "")
        if not secret:
            raise AuthConfigurationError(
                "SUPABASE_JWT_SECRET is required for legacy HS256 tokens."
            )
        signing_key = secret
    elif algorithm in {"ES256", "RS256"}:
        jwks_url = os.getenv("SUPABASE_JWKS_URL", "").strip()
        if not jwks_url and supabase_url:
            jwks_url = f"{supabase_url}/auth/v1/.well-known/jwks.json"
        if not jwks_url:
            raise AuthConfigurationError("SUPABASE_JWKS_URL or SUPABASE_URL is required.")
        try:
            signing_key = _jwks_client(jwks_url).get_signing_key_from_jwt(token).key
        except jwt.PyJWTError as exc:
            raise InvalidAccessToken("Invalid bearer token.") from exc
    else:
        raise InvalidAccessToken("Unsupported JWT signing algorithm.")

    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=[algorithm],
            audience=audience,
            issuer=issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
        return str(UUID(claims["sub"]))
    except (jwt.PyJWTError, ValueError, TypeError, KeyError) as exc:
        raise InvalidAccessToken("Invalid or expired bearer token.") from exc
