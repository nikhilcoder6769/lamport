import hashlib, json, os, subprocess, zipfile

os.chdir("/content/lamport")

# Use the EXACT plan.vllm.json emitted by `lamport plan` (with --kv-cache-dtype float16),
# adding only --max-model-len 1024 identically on BOTH sides.
p = json.load(open("/content/out/plan.vllm.json"))
p["args"] = [
    "--tensor-parallel-size", "1",
    "--max-num-seqs", "8",
    "--max-model-len", "1024",
    "--dtype", "float16",
    "--kv-cache-dtype", "float16",
]
json.dump(p, open("/content/out/plan_t4.vllm.json", "w"), indent=2)

b = json.loads(json.dumps(p))
b["args"] = [
    "--tensor-parallel-size", "1",
    "--max-model-len", "1024",
    "--dtype", "float16",
    "--kv-cache-dtype", "float16",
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
    if r.stdout: print(r.stdout[-3000:], flush=True)
    if r.stderr: print("STDERR:", r.stderr[-2000:], flush=True)
    logs.append(f"[{label}] $ {cmd}\nRC: {r.returncode}\n{r.stdout}\n{r.stderr}\n")

for fp in ("/content/out/ab.json", "/content/out/reverse.json"):
    if os.path.exists(fp):
        sc = f"python3 experiments/hackathon/score.py bench {fp}"
        r = subprocess.run(sc, shell=True, capture_output=True, text=True)
        print(f"\n$ {sc}\n{r.stdout}\n{r.stderr}", flush=True)
        logs.append(f"$ {sc}\n{r.stdout}\n{r.stderr}\n")

open("/content/out/scores_ch1.txt", "w").write("\n".join(logs))

# Rebuild complete results ZIP with SHA-256 manifest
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
print(json.dumps({k: v[:12] for k, v in sorted(manifest.items())}, indent=2), flush=True)
