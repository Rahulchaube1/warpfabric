# Multi-stage minimal Docker image shipping both the `warpfabric` Rust CLI and Python package
FROM rust:1.85-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv pkg-config && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cargo build --release -p warpfabric-cli \
    && pip3 install --break-system-packages maturin \
    && maturin build --release -o /dist

FROM python:3.12-slim
COPY --from=builder /src/target/release/warpfabric /usr/local/bin/warpfabric
COPY --from=builder /dist/warpfabric-*.whl /tmp/
RUN pip install --no-cache-dir /tmp/warpfabric-*.whl && rm -f /tmp/warpfabric-*.whl

ENTRYPOINT ["warpfabric"]
CMD ["--help"]
