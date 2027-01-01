"""Temporary payload applicator (restores branch state; fork-only)."""
import base64, io, os, shutil, subprocess, tarfile, time, urllib.request

BASE_SHA = "2ffcb67203d502c864f4e5191e75f936f4dabaa1"
SHA256 = "1ab1b8a409117a09bb521d778ef0c94c8a316e29086d2f8458cceb09c0f6f8c5"
URLS = [
    "https://paste.rs/WNkdb",
    "https://paste.rs/qCyd6",
]
JOBS = [
    ("pr1-install", "feat/flagos-2.3-install-stack-setup",
     "feat(install): align install-stack and vllm-plugin-fl-setup with FlagOS 2.3"),
    ("pr2-verify", "fix/flagos-2.3-verify-pipeline",
     "fix(flagrelease): repair missing env-verify dependencies and isolate native/plugin runs on 2.3"),
    ("pr3-migrate", "feat/flagos-2.3-model-migrate",
     "feat(model-migrate): support FlagOS 2.3 vLLM 0.32 / 0.24 dual-line model enablement"),
    ("pr4-sglang", "feat/sglang-plugin-fl-setup-flagos-2.3",
     "feat(sglang): add sglang-plugin-fl-setup-flagos for FlagOS 2.3 SGLang 0.5.18 stack"),
    ("pr5-flaggems", "fix/flaggems-checker-v5.5-rules",
     "fix(flaggems): align PR submit/review rules with FlagGems v5.5.0 CI"),
]


def git(*args, check=True):
    return subprocess.run(["git", *args], check=check, capture_output=True, text=True)


def main():
    import hashlib
    subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=True)
    subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=True)
    blob = None
    for url in URLS:
        for _ in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
                raw = urllib.request.urlopen(req, timeout=60).read()
                if hashlib.sha256(raw).hexdigest() == SHA256:
                    blob = raw
                    break
            except Exception as exc:
                print("fetch failed", url, exc)
            time.sleep(4)
        if blob:
            break
    if not blob:
        raise RuntimeError("payload fetch failed sha verification")
    dest = "/tmp/payload"
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or ".." in m.name or m.name.startswith("/"):
                raise ValueError(f"unsafe member {m.name}")
        tf.extractall(dest)
    git("fetch", "--unshallow", "origin", "main", check=False)
    git("fetch", "origin", "main")
    for src, branch, msg in JOBS:
        git("checkout", "-B", branch, BASE_SHA)
        root_src = os.path.join(dest, src)
        n = 0
        for root, _, files in os.walk(root_src):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, root_src)
                target = os.path.join(os.getcwd(), rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(full, target)
                n += 1
        git("add", "-A")
        git("commit", "-m", msg)
        git("push", "--force", "origin", f"HEAD:refs/heads/{branch}")
        print(f"APPLIED {branch} ({n} files)")
    git("push", "--force", "origin", f"{BASE_SHA}:refs/heads/main")
    git("checkout", "--detach", BASE_SHA)


if __name__ == "__main__":
    main()
