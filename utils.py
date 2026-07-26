"""
utils.py

Small shared helpers used by main.py / app.py so figure-saving and result
logging aren't duplicated in every script.
"""
import json
import os


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def poly_string(var, coeffs):
    a, b, c = coeffs
    sign_b = "+" if b >= 0 else "-"
    sign_c = "+" if c >= 0 else "-"
    return f"{var}_ss(u) = {a:.4f}u^2 {sign_b} {abs(b):.3f}u {sign_c} {abs(c):.3f}"
