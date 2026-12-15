class Warpfabric < Formula
  desc "Inspect Safetensors and estimate GPU memory for language models"
  homepage "https://github.com/Rahulchaube1/warpfabric"
  url "https://github.com/Rahulchaube1/warpfabric/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "d3a3d51b3548f809c6a7505a79825f7d3103dc0396bb3b72734436f9caa6b3c1"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/warpfabric-cli")
  end

  test do
    plan = shell_output("#{bin}/warpfabric plan --model llama-3.1-8b --gpus 1 --vram 24 " \
                        "--batch 4 --seq-len 8192 --precision bf16 --kv-precision fp16 --json")
    assert_equal 4.0, JSON.parse(plan).fetch("kv_cache_gb_per_gpu")
  end
end
