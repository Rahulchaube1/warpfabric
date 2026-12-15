# Homebrew Formula Template for WarpFabric CLI
# Tap setup: create repo `Rahulchaube1/homebrew-warpfabric` with `Formula/warpfabric.rb`
# Install: `brew install rahulchaube1/warpfabric/warpfabric`
class Warpfabric < Formula
  desc "Unified zero-copy Rust tensor fabric, KV-cache, Safetensors & Zero-OOM planner CLI"
  homepage "https://github.com/Rahulchaube1/warpfabric"
  url "https://github.com/Rahulchaube1/warpfabric/archive/refs/tags/v0.1.0.tar.gz"
  license any_of: ["MIT", "Apache-2.0"]
  head "https://github.com/Rahulchaube1/warpfabric.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/warpfabric-cli")
  end

  test do
    assert_match "WarpFabric", shell_output("#{bin}/warpfabric doctor")
  end
end
