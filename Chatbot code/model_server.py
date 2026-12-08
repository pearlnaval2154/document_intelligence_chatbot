"""Start Folio's answer-model server (llama.cpp's llama-server) on loopback.

Folio talks to llama-server directly rather than through Ollama because llama-server can save the model's
reading of a PDF to disk and load it back in a fraction of a second (slot save/restore). That is what makes the
first question about a freshly uploaded PDF fast. The model weights are the ones Ollama already downloaded.

Run: python model_server.py            (replaces itself with llama-server)
     python model_server.py --print    (prints the command instead)
"""

import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from urllib.parse import urlparse

from local_model import CHAT_MODEL, CHAT_URL, KV_DIR, NUM_CTX

ROOT = Path(__file__).resolve().parent


def ollama_model_dirs():
    if os.environ.get('OLLAMA_MODELS'):
        yield Path(os.environ['OLLAMA_MODELS'])
    yield ROOT / '.models' / 'ollama'
    yield Path.home() / '.ollama' / 'models'
    yield Path('/usr/share/ollama/.ollama/models')
    yield Path('/var/lib/ollama/models')


def model_file(name=CHAT_MODEL) -> Path:
    """Path of the GGUF weights Ollama stored for a model such as 'qwen3.5:4b-q4_K_M' (or FOLIO_CHAT_GGUF)."""
    if os.environ.get('FOLIO_CHAT_GGUF'):
        return Path(os.environ['FOLIO_CHAT_GGUF'])
    model, _, tag = name.partition(':')
    namespace, _, model = model.rpartition('/')
    for root in ollama_model_dirs():
        manifest = root / 'manifests' / 'registry.ollama.ai' / (namespace or 'library') / model / (tag or 'latest')
        if manifest.is_file():
            layers = json.loads(manifest.read_text())['layers']
            digest = next(layer['digest'] for layer in layers if layer['mediaType'] == 'application/vnd.ollama.image.model')
            blob = root / 'blobs' / digest.replace(':', '-')
            if blob.is_file():
                return blob
    raise SystemExit(f'Could not find the {name} weights. Run: ollama pull {name}')


def server_binary() -> Path:
    candidates = [os.environ.get('FOLIO_LLAMA_SERVER'), ROOT / '.models' / 'ollama-runtime' / 'llama-server',
                  shutil.which('llama-server'), '/Applications/Ollama.app/Contents/Resources/llama-server',
                  '/usr/local/lib/ollama/llama-server', '/usr/lib/ollama/llama-server']
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate)
    raise SystemExit('Could not find llama-server. Set FOLIO_LLAMA_SERVER to its path (see README).')


def command() -> list[str]:
    url = urlparse(CHAT_URL)
    KV_DIR.mkdir(parents=True, exist_ok=True)
    return [str(server_binary()), '--model', str(model_file()), '--host', url.hostname or '127.0.0.1',
            '--port', str(url.port or 11436), '--no-webui', '--offline', '-c', str(NUM_CTX), '-np', '1',
            '--no-jinja', '--flash-attn', 'auto', '-b', '512', '-ub', '512',
            '--slot-save-path', str(KV_DIR),
            # Saved readings live on disk (see local_model.read); keep the in-memory prompt cache small.
            '--cache-ram', os.environ.get('FOLIO_CACHE_RAM_MB', '1024'), '-sps', '0.5']


if __name__ == '__main__':
    cmd = command()
    if '--print' in sys.argv:
        print(shlex.join(cmd))
    else:
        os.execv(cmd[0], cmd)
