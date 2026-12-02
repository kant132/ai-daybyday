"""环境自检：python env_check.py"""

import platform
import sys


def main() -> int:
    print("python  :", sys.version.split()[0])
    print("platform:", platform.platform())

    try:
        import torch
    except ImportError:
        print("\n[FAIL] 没有找到 torch。")
        print("  uv pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("  python -m pip install torch")
        return 1

    print("torch   :", torch.__version__)
    print("cuda    :", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("gpu     :", torch.cuda.get_device_name(0))
        print("capability:", torch.cuda.get_device_capability(0))
        try:
            free, total = torch.cuda.mem_get_info()
            print(f"vram    : {free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
        except Exception:
            pass

    x = torch.randn(2, 3)
    print("matmul  :", tuple((x @ x.T).shape))

    g = torch.autograd.grad((x ** 2).sum(), x)[0]
    print("autograd:", tuple(g.shape))

    ok = True
    if tuple((x @ x.T).shape) != (2, 2):
        print("[FAIL] matmul shape 不对")
        ok = False
    if tuple(g.shape) != (2, 3):
        print("[FAIL] autograd shape 不对")
        ok = False

    print("\nOK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
