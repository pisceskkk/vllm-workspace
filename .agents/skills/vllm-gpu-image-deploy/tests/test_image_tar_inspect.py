import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile

import pytest


@pytest.mark.parametrize("oci", [False, True])
@pytest.mark.parametrize("corrupt", [False, True])
def test_config_identity(tmp_path, oci, corrupt):
    config = json.dumps({
        "config": {"Env": ["VLLM_BUILD_COMMIT=test-commit"]},
        "rootfs": {"diff_ids": ["sha256:test-layer"]},
    }).encode()
    digest = hashlib.sha256(config).hexdigest()
    name = f"blobs/sha256/{digest}" if oci else f"{digest}.json"
    image = tmp_path / "image.tar"
    with tarfile.open(image, "w") as archive:
        for path, payload in {
            "manifest.json": json.dumps([{"Config": name, "Layers": []}]).encode(),
            name: config + (b" " if corrupt else b""),
        }.items():
            member = tarfile.TarInfo(path)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    script = pathlib.Path(__file__).resolve().parents[1] / "scripts/image_tar_inspect.py"
    result = subprocess.run(
        [sys.executable, str(script), "--image-tar", str(image)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if corrupt:
        assert result.returncode != 0
        assert "does not match its SHA256" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout)
        assert payload["image_id"] == f"sha256:{digest}"
        assert payload["vllm_build_commit"] == "test-commit"
