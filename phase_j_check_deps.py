mods = ["torch", "transformers", "peft", "accelerate", "qwen_vl_utils", "PIL", "datasets", "torchvision"]
for name in mods:
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "ok"), flush=True)
    except Exception as exc:
        print(name, "MISSING", type(exc).__name__, flush=True)
