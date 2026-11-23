FROM rust:1.83-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
COPY Cargo.toml ./
COPY src ./src
COPY tests ./tests

RUN cargo build --release

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libssl3 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/db /app/data
COPY --from=builder /app/backend/target/release/backend /usr/local/bin/bess-backend

ENV RUST_HOST=0.0.0.0
ENV RUST_PORT=8230
ENV DATABASE_URL=sqlite:///app/db/bess_optimizer.db?mode=rwc
ENV RUST_LOG=backend=info,tower_http=info

EXPOSE 8230

CMD ["bess-backend"]
