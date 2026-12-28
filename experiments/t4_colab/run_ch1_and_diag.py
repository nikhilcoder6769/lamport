import hashlib, json, os, subprocess, zipfile
import numpy as np
import yaml
from lamport import _core, machine, public

os.chdir("/content/lamport")

# 1. Diagnose why crossmodel.yaml (smollm3-3b) had <5 points in score.py calibration
print("=== DIAGNOSE smollm3-3b (crossmodel.yaml) ===")
base = machine.load("machines/t4-fp16-1.yaml").data
cal_doc = json.loads(_core.load_calibration("/content/out/t4-fp16-1.vllm.calib.yaml")[0])
print("calib doc keys:", sorted(cal_doc.keys()))
try:
    pts = public.load_corpus("/content/out/crossmodel.yaml")
    print(f"loaded {len(pts)} points from crossmodel.yaml")
    for p in pts:
        try:
            res = _core.predict_point(str(machine.load("machines/t4-fp16-1.yaml").path), p.model, p.tp, p.concurrency, p.isl, p.osl, p.weight_format, p.kv_format, p.engine, "/content/out/t4-fp16-1.vllm.calib.yaml")
            print(f"  OK {p.id}: {res}")
        except Exception as e:
            print(f"  ERR {p.id}: {type(e).__name__}: {e}")
except Exception as e:
    print("load_corpus err:", e)

# Also print exact per-point errors on fit.yaml & heldout.yaml using score.py's _FilePredictor
import sys
sys.path.insert(0, "experiments/hackathon")
import score as hscore
cal_p = hscore._FilePredictor(base, "/content/out/t4-fp16-1.vllm.calib.yaml", "t4-fp16-1")
unc_p = hscore._FilePredictor(base, None, "t4-fp16-1")
x = np.zeros(0)
for split_name in ("fit", "heldout", "crossmodel"):
    print(f"\n--- {split_name}.yaml ---")
    errs_c, errs_u = [], []
    for p in public.load_corpus(f"/content/out/{split_name}.yaml"):
        try:
            pc = cal_p.predict(p, x)
            pu = unc_p.predict(p, x)
            ec = (pc / p.value - 1) * 100
            eu = (pu / p.value - 1) * 100
            errs_c.append(abs(ec))
            errs_u.append(abs(eu))
            print(f"  {p.id:36s} meas={p.value*1e3:6.2f}ms  unc={pu*1e3:6.2f}ms ({eu:+6.1f}%)  cal={pc*1e3:6.2f}ms ({ec:+6.1f}%)")
        except Exception as e:
            print(f"  SKIP {p.id}: {type(e).__name__}: {e}")
    if errs_c:
        print(f"  MEDIAN |err|: uncal={np.median(errs_u):.2f}%, cal={np.median(errs_c):.2f}% (n={len(errs_c)})")

# 2. Challenge 1: Forward (baseline->plan) and Reversed (plan->baseline) A/B
print("\n=== CHALLENGE 1: lamport bench ab (AB + BA) ===")
p = json.load(open("/content/out/plan.vllm.json"))
p["args"] = [
    "--tensor-parallel-size", "1",
    "--max-num-seqs", "8",
    "--max-model-len", "1024",
    "--dtype", "float16",
    "--kv-cache-dtype", "auto",
]
json.dump(p, open("/content/out/plan_t4.vllm.json", "w"), indent=2)

b = json.loads(json.dumps(p))
b["args"] = [
    "--tensor-parallel-size", "1",
    "--max-model-len", "1024",
    "--dtype", "float16",
    "--kv-cache-dtype", "auto",
]
json.dump(b, open("/content/out/baseline_t4.vllm.json", "w"), indent=2)

cmds = [
    ("forward", "lamport bench ab /content/out/plan_t4.vllm.json --baseline /content/out/baseline_t4.vllm.json --model Qwen/Qwen3-0.6B-Base --prompt-tokens 512 --output-tokens 128 --concurrency 8 --requests 40 --seed 42 --port 8000 -o /content/out/ab.json"),
    ("reverse", "lamport bench ab /content/out/baseline_t4.vllm.json --baseline /content/out/plan_t4.vllm.json --model Qwen/Qwen3-0.6B-Base --prompt-tokens 512 --output-tokens 128 --concurrency 8 --requests 40 --seed 42 --port 8000 -o /content/out/reverse.json"),
]
logs = []
for label, cmd in cmds:
    print(f"\n[{label}] $ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"RC: {r.returncode}", flush=True)
    if r.stdout: print(r.stdout[-2500:], flush=True)
    if r.stderr: print("STDERR:", r.stderr[-2000:], flush=True)
    logs.append(f"[{label}] $ {cmd}\nRC: {r.returncode}\n{r.stdout}\n{r.stderr}\n")

for fp in ("/content/out/ab.json", "/content/out/reverse.json"):
    if os.path.exists(fp):
        sc = f"python3 experiments/hackathon/score.py bench {fp}"
        r = subprocess.run(sc, shell=True, capture_output=True, text=True)
        print(f"\n$ {sc}\n{r.stdout}\n{r.stderr}", flush=True)
        logs.append(f"$ {sc}\n{r.stdout}\n{r.stderr}\n")

open("/content/out/scores_ch1.txt", "w").write("\n".join(logs))

# 3. Also test exact-fit with bw,c0 using raw bytes & save summary ZIP
zip_path = "/content/lamport_t4_colab_results.zip"
manifest = {}
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk("/content/out"):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, "/content/out")
            data = open(fp, "rb").read()
            manifest[rel] = hashlib.sha256(data).hexdigest()
            z.write(fp, rel)
    z.writestr("sha256_manifest.json", json.dumps(manifest, indent=2))
print(f"\nDONE! Created {zip_path} ({os.path.getsize(zip_path):,} bytes, {len(manifest)} files)", flush=True)
