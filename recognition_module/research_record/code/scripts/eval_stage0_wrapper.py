import ctypes, pynvml, runpy, sys, builtins, torch
pynvml.nvmlLib = ctypes.CDLL(r"C:\Windows\System32\nvml.dll")
_orig = torch.load
def _load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig(*a, **k)
torch.load = _load
builtins.input = lambda *a, **k: "1"
sys.argv = ["scripts/train_gcn.py", "--config", "3001", "--gpus", "0",
            "--work_dir", "./workdir/stage_0_reference_full", "--evaluate"]
runpy.run_path("scripts/train_gcn.py", run_name="__main__")
