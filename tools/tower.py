"""Stage files in a private temporary folder and run as an unprivileged uid on Tower."""
import os, re, shlex, subprocess, sys, uuid
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = os.environ.get("LAB_HOST")
MARKER = ROOT / "build" / "tower-path"

def ssh_command(*argv):
    if not HOST or HOST.startswith("-"):
        raise ValueError("Set LAB_HOST to the SSH alias of your GPU host. For local inference, use make offline.")
    return ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=10",
            "-oServerAliveCountMax=3", HOST, shlex.join(argv)]

def ssh(*argv, **kw):
    return subprocess.run(ssh_command(*argv),check=True,**kw)

@lru_cache
def setup():
    MARKER.parent.mkdir(exist_ok=True)
    old = MARKER.read_text().strip() if MARKER.exists() else ""
    pattern = r"/tmp/codec-experiment-[a-zA-Z0-9_-]+"
    if old and not re.fullmatch(pattern, old):
        raise ValueError("Unexpected Tower staging marker")
    p = ssh("python3", "-c", """
import os, tempfile, sys, stat
p = sys.argv[1]
if p and os.path.lexists(p):
    s = os.lstat(p)
    w = os.lstat(p+'/work')
    if not (stat.S_ISDIR(s.st_mode) and s.st_uid == 0 and not s.st_mode & 0o022
            and stat.S_ISDIR(w.st_mode) and w.st_uid == 65534):
        raise RuntimeError('Unsafe staging directory; remove the local marker and retry')
else:
    p = tempfile.mkdtemp(prefix='codec-experiment-', dir='/tmp')
    os.chown(p, 0, 65534)
    os.chmod(p, 0o750)
    os.mkdir(p+'/work', 0o700)
    os.chown(p+'/work', 65534, 65534)
print(p)
""", old, capture_output=True, text=True).stdout.strip()
    if not re.fullmatch(pattern, p):
        raise RuntimeError("Unexpected Tower staging response")
    if old != p:
        MARKER.write_text(p)
    return p

def run(*args, timeout=90, **kwargs):
    p = setup()
    return ssh("setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
               "env", "-i", "PATH=/usr/bin:/bin:/usr/local/bin", "HOME="+p+"/work", "TMPDIR="+p+"/work",
               "PYTHONPATH="+p+"/work/tinygrad:"+p+"/work/pkg", "PYTHONDONTWRITEBYTECODE=1", "LC_ALL=C",
               "OPENBLAS_NUM_THREADS=4", "LIBC_PATH=/lib64/libc.so.6", "NVJITLINK_PATH="+p+"/libnvJitLink.so.12",
               "timeout", "-k", "5", str(timeout), "sh", "-ec", 'cd "$1"; shift; exec "$@"', "runner", p, *args,
               **kwargs)

def put(*paths):
    p = setup()
    if len(set(Path(x).name for x in paths)) != len(paths):
        raise ValueError("Duplicate staged filenames")
    for path in paths:
        if not re.fullmatch(r"[\w][\w.-]*", Path(path).name) or not Path(path).is_file():
            raise ValueError(f"Unexpected filename: {path}")
    # Never truncate a library mapped by a running experiment. Publish each
    # complete file with rename; the old inode remains valid until close.
    tmp = p + "/.upload-" + uuid.uuid4().hex
    ssh("mkdir", "-m", "700", tmp)
    try:
        subprocess.run(["scp", "-q", "-O", "-oBatchMode=yes", *paths, f"{HOST}:{tmp}/"], check=True)
        ssh("python3","-c","""
import os,sys
from pathlib import Path
tmp=Path(sys.argv[1])
for f in tmp.iterdir():
    f.chmod(0o755 if f.stat().st_mode & 0o111 else 0o644)
    os.replace(f,tmp.parent/f.name)
tmp.rmdir()
""",tmp)
    except Exception:
        ssh("python3","-c","import shutil,sys;shutil.rmtree(sys.argv[1],ignore_errors=True)",tmp)
        raise

def fetch(name, dest):
    if not re.fullmatch(r"[\w][\w.-]*", name):
        raise ValueError("Expected a single filename")
    tmp=Path(dest).with_name(Path(dest).name+".part")
    try:
        with tmp.open("wb") as f:
            run("cat", "work/"+name, stdout=f)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

def container_command(*args, timeout=600, interactive=False):
    """Isolated CUDA runtime, with access to just this experiment's staging area."""
    p=setup()
    image=os.environ.get("LAB_IMAGE")
    if not image or image.startswith("-"):
        raise ValueError("Set LAB_IMAGE to a local CUDA development image on the GPU host.")
    return ssh_command("docker","run",*(["-i"] if interactive else []),"--pull=never","--rm","--network=none","--read-only",
               "--gpus","device=0","--user=65534:65534","--cap-drop=ALL","--security-opt=no-new-privileges",
               "--tmpfs=/tmp:rw,nosuid,nodev,size=768m","--ipc=private","--shm-size=128m",
               "-e","HOME=/tmp","-e","NVIDIA_DRIVER_CAPABILITIES=compute,video,utility",
               "-e","OMP_NUM_THREADS=4","-e","OPENBLAS_NUM_THREADS=4","-e","PYTHONDONTWRITEBYTECODE=1",
               "-v",p+":/lab:ro","-v",p+"/work:/lab/work:rw","-w","/lab",
               "--entrypoint=/usr/bin/timeout",image,"-k","10",str(timeout),*args)

def container(*args, timeout=600, **kw):
    return subprocess.run(container_command(*args,timeout=timeout),check=True,**kw)

def record(filename, *args, timeout=90):
    result = run(*args, timeout=timeout, stdout=subprocess.PIPE)
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/filename).write_bytes(result.stdout)
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.flush()

def main(cmd,*argv):
    if cmd == "put": put(*argv)
    elif cmd == "run": run(*argv)
    elif cmd == "fetch": fetch(*argv)
    elif cmd == "record": record(*argv)
    elif cmd == "cuda": container(*argv)
    elif cmd == "path": print(setup())
    else: raise SystemExit("use put, run, record, fetch or path")

if __name__ == "__main__":
    try: main(*sys.argv[1:])
    except subprocess.CalledProcessError as exc: sys.exit(exc.returncode)
