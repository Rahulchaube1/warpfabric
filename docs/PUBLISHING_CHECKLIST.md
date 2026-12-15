# Publishing & Distribution Checklist (Publish Everywhere)

WarpFabric ships with automated CI/CD and packaging manifests for **7 major developer distribution channels**.

## 1. GitHub Releases
Check the [release assets](https://github.com/Rahulchaube1/warpfabric/releases) before linking to a wheel. A Git tag alone only provides source archives. For a Linux build, verify the CLI and wheels and compare each uploaded digest with the release checksums.

## 2. PyPI (`pip install warpfabric`) — Zero-Secret OIDC Trusted Publishing
1. Go to [https://pypi.org/manage/account/publishing/](https://pypi.org/manage/account/publishing/) → **Add a new pending publisher**:
   - **PyPI Project Name:** `warpfabric`
   - **Owner:** `Rahulchaube1`
   - **Repository:** `warpfabric`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
2. In GitHub repo **Settings → Environments**, create an environment named `pypi`, and in **Settings → Secrets and variables → Actions → Variables**, add `ENABLE_PYPI_PUBLISH=true`.
3. Re-run the `Release` workflow or push tag `v0.1.1` — GitHub Actions automatically builds Linux (`x86_64` + `aarch64`), macOS (`arm64`), Windows (`x64`) wheels + sdist and publishes them to PyPI with zero long-lived API tokens!
4. Or publish manually right now from a local terminal:
   ```bash
   maturin publish --release
   ```

## 3. crates.io (`cargo add warpfabric-core` / `cargo install warpfabric-cli`)
1. Generate an API token at [https://crates.io/settings/tokens](https://crates.io/settings/tokens).
2. Add it as repository secret `CARGO_REGISTRY_TOKEN` and set repository variable `ENABLE_CRATES_PUBLISH=true` (or publish directly):
   ```bash
   cargo login
   cargo publish -p warpfabric-core
   sleep 20
   cargo publish -p warpfabric-cli
   ```

## 4. Docker / GitHub Container Registry (GHCR)
```bash
docker build -t ghcr.io/rahulchaube1/warpfabric:0.1.0 .
docker push ghcr.io/rahulchaube1/warpfabric:0.1.0
```

## 5. Homebrew

The repository doubles as a custom tap. Update the version and SHA-256 in [the formula](../Formula/warpfabric.rb) for each tagged source archive. Test with a fresh installation.

```sh
brew tap rahulchaube1/warpfabric https://github.com/Rahulchaube1/warpfabric.git
brew trust --formula rahulchaube1/warpfabric/warpfabric
brew install rahulchaube1/warpfabric/warpfabric
brew test rahulchaube1/warpfabric/warpfabric
```

## 6. Conda-Forge (`conda install -c conda-forge warpfabric`)
- Open a PR to [`conda-forge/staged-recipes`](https://github.com/conda-forge/staged-recipes) using [`packaging/conda/meta.yaml`](../packaging/conda/meta.yaml) (adding the release tarball `sha256`).

## 7. Windows Scoop (`scoop install warpfabric`)
- Add [`packaging/scoop/warpfabric.json`](../packaging/scoop/warpfabric.json) to your Scoop bucket repo (e.g., `Rahulchaube1/scoop-bucket`) once the Windows release zip is uploaded by the `release.yml` workflow.
