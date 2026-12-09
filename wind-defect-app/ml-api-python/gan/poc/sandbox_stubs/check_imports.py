"""Step 6 checker: CPU PyTorch status and CycleGAN module imports. Run by the sandbox python with cwd = the pinned repository.

  python check_imports.py <repo_dir> [<json_out>]
Stops at the first unexpected import and reports the exact missing module. Never installs anything. No training, no inference.
"""
import importlib
import json
import platform
import sys

REQUIRED_MODULES = [
    "util", "util.util", "util.image_pool", "util.html", "util.visualizer",
    "options", "options.base_options", "options.train_options", "options.test_options",
    "data", "data.base_dataset", "data.image_folder", "data.unaligned_dataset",
    "models", "models.base_model", "models.networks", "models.cycle_gan_model",
]


def main(argv):
    repo = argv[1]
    out = argv[2] if len(argv) > 2 else None
    sys.path.insert(0, repo)
    report = {"python": platform.python_version(), "machine": platform.machine(), "executable": sys.executable}
    import numpy
    import PIL
    import torch
    import torchvision
    report.update({"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": numpy.__version__,
                   "pillow": PIL.__version__, "torch_cuda_version": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(), "default_device": "cuda" if torch.cuda.is_available() else "cpu",
                   "torch_threads": torch.get_num_threads(), "mps_available": bool(getattr(torch.backends, "mps", None)
                                                                                    and torch.backends.mps.is_available())})
    print("Python      :", report["python"], report["machine"])
    print("torch       :", report["torch"], "| torchvision:", report["torchvision"], "| numpy:", report["numpy"], "| Pillow:", report["pillow"])
    print("torch.version.cuda =", report["torch_cuda_version"], "| torch.cuda.is_available() =", report["cuda_available"])
    print("torch device:", torch.device("cpu"), "(default tensor device:", torch.zeros(1).device, ")")
    ok = (report["torch_cuda_version"] is None and report["cuda_available"] is False and torch.zeros(1).device.type == "cpu"
          and report["torch"].split("+")[0] == "2.4.0" and report["torch"].endswith("+cpu")
          and report["torchvision"].split("+")[0] == "0.19.0" and report["pillow"] == "11.3.0")
    print("CPU-ONLY CHECK:", "PASS" if ok else "FAIL")
    imported, missing = [], None
    for name in REQUIRED_MODULES:
        try:
            m = importlib.import_module(name)
            imported.append({"module": name, "file": getattr(m, "__file__", None)})
            print("  import OK  ", name)
        except ModuleNotFoundError as e:
            missing = {"module_requested": name, "missing_module": e.name, "error": str(e)}
            print("  IMPORT FAILED:", name, "-> missing module:", e.name)
            break
        except Exception as e:  # noqa: BLE001
            missing = {"module_requested": name, "missing_module": None, "error": f"{type(e).__name__}: {e}"}
            print("  IMPORT FAILED:", name, "->", type(e).__name__, e)
            break
    import dominate
    import wandb
    report["wandb_is_stub"] = bool(getattr(wandb, "__poc_stub__", False))
    report["dominate_is_stub"] = bool(getattr(dominate, "__poc_stub__", False))
    report["imported_modules"] = imported
    report["import_failure"] = missing
    report["cpu_only_ok"] = ok
    print("wandb stand-in:", report["wandb_is_stub"], "| dominate stand-in:", report["dominate_is_stub"])
    # every module the repo imported must come from the repo, the venv, or the stdlib (no stray locations)
    stray = sorted({m["file"] for m in imported if m["file"] and not str(m["file"]).lower().startswith(repo.lower())})
    report["modules_outside_repo"] = stray
    all_ok = ok and missing is None and report["wandb_is_stub"] and report["dominate_is_stub"] and not stray
    report["all_ok"] = all_ok
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print("IMPORT VALIDATION:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
