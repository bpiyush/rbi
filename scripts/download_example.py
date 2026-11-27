"""Download a checksum-verified input already shown on the public project page."""

import json
import urllib.request

from rbi.common import ROOT, sha256

config = json.loads((ROOT / "examples/manifest.json").read_text())
output = ROOT / "examples" / config["filename"]
if not output.is_file():
    with urllib.request.urlopen(config["url"]) as response:
        data = response.read()
    output.write_bytes(data)
if sha256(output) != config["sha256"]:
    output.unlink()
    raise ValueError("Example checksum mismatch")
print(output)
