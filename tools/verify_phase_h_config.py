import json
from pathlib import Path

p = Path("artifacts/phase_h/postprocess_phase_h.json")
d = json.loads(p.read_text())
print("model_names", d["model_names"])
expected_names = [
    "merged24k",
    "e2e",
    "v2_392",
    "v2_392_mirror",
    "qwen7b",
    "qwen7b_mirror",
]
assert d["model_names"] == expected_names
for source, config in d["sources"].items():
    w = config["weights"]
    sym3 = abs(w[2] - w[3]) < 1e-12
    sym7 = abs(w[4] - w[5]) < 1e-12
    print(
        source,
        "shrink",
        config["shrink_factor"],
        "pool_alpha",
        config["pool_alpha"],
        "mirror3",
        sym3,
        "mirror7",
        sym7,
        "w7",
        round(w[4] + w[5], 4),
        "w3",
        round(w[2] + w[3], 4),
        "mode",
        config["mode"],
    )
    assert sym3 and sym7
    assert w[4] + w[5] >= w[2] + w[3]

tartan = d["sources"]["tartan_drive"]
assert tartan["shrink_factor"] >= 0.96
assert tartan["pool_alpha"] >= 0.70
print("CONFIG_OK")
