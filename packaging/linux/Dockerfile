FROM python:3.12-slim-bookworm
ARG VERSION
LABEL org.opencontainers.image.source="https://github.com/Rahulchaube1/warpfabric" org.opencontainers.image.version="$VERSION" org.opencontainers.image.licenses="MIT OR Apache-2.0"
COPY --chmod=755 warpfabric /usr/local/bin/warpfabric
COPY --chmod=644 LICENSE-* /usr/share/doc/warpfabric/
COPY *.whl /tmp/
RUN python -m pip install --no-index --no-cache-dir /tmp/*.whl
USER 65532:65532
ENTRYPOINT ["warpfabric"]
CMD ["--help"]
