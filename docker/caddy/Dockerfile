# ═══════════════════════════════════════════════════════════════════════════════
# Caddy with per-IP rate limiting, for the public deployment
#
# Core Caddy has no rate limiter, so this image adds the caddy-ratelimit module.
# Used by docker-compose.azure.yml; see docs/deployment_azure.md.
#
# Both versions are pinned so that a rebuild gives the same proxy. The module
# publishes no releases, so it is pinned to a commit.
# ═══════════════════════════════════════════════════════════════════════════════

ARG CADDY_VERSION=2.11.9

FROM caddy:${CADDY_VERSION}-builder AS builder

ARG RATELIMIT_COMMIT=5625512f24f6f59d6f64fb3aafe5eecff0b286db
RUN xcaddy build --with github.com/mholt/caddy-ratelimit@${RATELIMIT_COMMIT}

FROM caddy:${CADDY_VERSION}

COPY --from=builder /usr/bin/caddy /usr/bin/caddy
COPY docker/caddy/Caddyfile /etc/caddy/Caddyfile
