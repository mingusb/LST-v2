"""Separate the frozen burn reference from the inference device.

An older adapter was calibrated against retention_dev. Loading its fifty
numbers is independent of where the model runs. A new development run can
bind the adapter to retention_cuda_dev, including the report digest.
"""
from pathlib import Path


def reference_path(folder, device, *, pinned=None):
    """Return the development report and its device. Never switch execution."""
    device = str(device)
    name = str(pinned) if pinned is not None else device
    if name == "cpu":
        return Path(folder) / "retention_dev/report.json", "cpu"
    if name != "cuda" and not (name.startswith("cuda:") and name[5:].isdigit()):
        raise ValueError(f"Unsupported reference device {name}")
    path = Path(folder) / "retention_cuda_dev/report.json"
    if pinned is not None or path.is_file():
        return path, name
    return Path(folder) / "retention_dev/report.json", "cpu"


def check_reference(record, device, calibration, digest):
    """A recorded film may use a distinct frozen calibration device."""
    if (record["device"] != str(device)
            or record.get("calibration_device", record["device"]) != calibration
            or record["calibration"] != digest):
        raise ValueError("Wrong inference device or development reference")


def check_binding(record, identity):
    """Legacy adapters and features were bound to retention_dev."""
    if record.get("calibration_device","cpu") != identity.get("device","cpu"):
        raise ValueError("Wrong adapter calibration device")
    if ("calibration_sha256" in record and
            record["calibration_sha256"] != identity.get("calibration_sha256")):
        raise ValueError("Wrong adapter calibration report")


def readout_root(root, device):
    """Keep new GPU fitting shards separate from the archived CPU shards."""
    return root if str(device) == "cpu" else root / str(device).replace(":", "_")
