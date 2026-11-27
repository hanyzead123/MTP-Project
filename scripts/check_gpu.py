import torch

print("=" * 50)
print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)

    print("GPU:", gpu.name)
    print("VRAM:", round(gpu.total_memory / 1024**3, 2), "GB")
    print("BF16 supported:", torch.cuda.is_bf16_supported())

    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x

    print("GPU computation successful:", y.is_cuda)

else:
    print("ERROR: CUDA is not available.")

print("=" * 50)