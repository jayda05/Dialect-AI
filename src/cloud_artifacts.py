"""Fetch only the six authorized dialogue artifacts, verifying the release digest."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

FILES = (
    "outputs/seq2seq/final/config.json",
    "outputs/seq2seq/final/multilingual_bpe.model",
    "outputs/seq2seq/final/final_seq2seq.pt",
    "outputs/transformer_scratch/final/config.json",
    "outputs/transformer_scratch/final/spm_dialogue.model",
    "outputs/transformer_scratch/final/final_transformer.pt",
)
URL = "https://github.com/jayda05/Dialect-AI/releases/download/cloud-dialogue-v1/dialect-ai-dialogue.zip"
LIMIT = 300 * 1024**2

def ensure_cloud_artifacts(root):
    root = Path(root)
    if all((root / name).is_file() for name in FILES):
        return
    manifest = json.loads((root / "cloud_artifacts.json").read_text(encoding="utf-8-sig"))
    if manifest["url"] != URL:
        raise ValueError("Unexpected checkpoint release URL")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        archive = tmp / "weights.zip"
        sha = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > LIMIT:
                    raise ValueError("Checkpoint archive exceeds size limit")
                sha.update(chunk)
                out.write(chunk)
        if sha.hexdigest().lower() != manifest["sha256"].lower():
            raise ValueError("Checkpoint release checksum mismatch")
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            names = [m.filename.replace("\\", "/") for m in members]
            if len(names) != len(FILES) or set(names) != set(FILES):
                raise ValueError("Unexpected checkpoint archive contents")
            if sum(m.file_size for m in members) > LIMIT:
                raise ValueError("Uncompressed checkpoint archive exceeds size limit")
            for name, member in zip(names, members):
                target = tmp / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        for name in FILES:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (tmp / name).replace(target)
