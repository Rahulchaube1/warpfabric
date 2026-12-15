# Publishing WarpFabric

Start with a clean checkout. Confirm the version in `Cargo.toml` and `pyproject.toml` matches the release tag. Review [CI](https://github.com/Rahulchaube1/warpfabric/actions/workflows/ci.yml) and run the tests in [CONTRIBUTING.md](../CONTRIBUTING.md). Use a new version when code changes after a release.

## GitHub Releases

For a tag with an empty draft release, run [Publish tested Linux binaries](../.github/workflows/linux-release.yml) from `main` with the existing tag. It builds the tagged sources, tests the CLI and both Python wheels, and publishes the draft with `SHA256SUMS.txt`. The optional container job publishes the Linux x86-64 image to `ghcr.io/rahulchaube1/warpfabric` using the version without the leading `v`.

Once the release is public, run [Add Windows and macOS release files](../.github/workflows/desktop-release.yml) on the same tag. It appends tested binaries and a separate `SHA256SUMS-desktop.txt`. These jobs leave existing release files in place. Retry only failed jobs if an earlier step already published assets.

Download each set of assets and compare their checksums before linking them in the README. On Linux use `sha256sum --check SHA256SUMS.txt` and `sha256sum --check SHA256SUMS-desktop.txt` in the download directory.

## Package registry access

Use [Release](../.github/workflows/release.yml) on `main` with **Check publishing access** selected to check PyPI's trusted publisher and the presence of the Cargo secret without publishing. The Cargo check cannot verify token scope. Keep credentials in the repository's Actions secrets or a secure local credential store.

### PyPI

Configure a [trusted publisher](https://pypi.org/manage/account/publishing/) for project `warpfabric`, repository `Rahulchaube1/warpfabric`, workflow `release.yml`, and GitHub environment `pypi`. Set the repository variable `ENABLE_PYPI_PUBLISH=true` for automatic tagged releases. Only Python wheels and the Python source distribution belong in the upload directory. Verify the files and supported interpreters on the project page after upload.

### crates.io

Use a [Cargo token](https://crates.io/settings/tokens) with permission to publish the two crates. Set the repository secret `CARGO_REGISTRY_TOKEN` and variable `ENABLE_CRATES_PUBLISH=true` for automatic tagged releases. Verify both crates together using a recent stable Cargo.

```sh
cargo publish --locked --dry-run -p warpfabric-core -p warpfabric-cli
```

The CLI depends on the core crate. For manual publication, publish the core first and confirm the new version is available in the registry before publishing the CLI.

## Package managers

- **Homebrew** uses this repository as a custom tap. Update the tagged source URL and SHA-256 in [the formula](../Formula/warpfabric.rb). Follow the [install instructions](../README.md#homebrew) and run `brew test rahulchaube1/warpfabric/warpfabric`.
- **Scoop** uses [a standalone manifest](../packaging/scoop/warpfabric.json). Verify the ZIP contains `warpfabric.exe` at its root. Pin its URL and SHA-256 using the desktop release checksums.
- **Conda-forge** requires a separate [staged-recipes](https://github.com/conda-forge/staged-recipes) review. The [draft recipe](../packaging/conda/meta.yaml) references the GitHub source archive. Confirm maintainer participation, license bundling and a successful Conda build before submission.
