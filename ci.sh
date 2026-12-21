#!/usr/bin/env bash
# Check and test the installed wheel using the checked-in dependency lock.
# Publishing separately checks installation without that lock or its overrides.
set -euo pipefail

# Pinned to the first uv release with webpki-root-certs 1.0.10, which drops the
# compromised eMudhra root (INC-2436); any later release is safe.
if [[ "$(uv --version | cut -d ' ' -f2)" != "0.13.4" ]]; then
  echo 'error: uv 0.13.4 is required' >&2
  exit 1
fi
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
export UV_PROJECT_ENVIRONMENT="$WORK_DIR/.venv"
export PYTHONDONTWRITEBYTECODE=1
WHEEL_DIR="${REFLECTION_CI_WHEEL_DIR:-$WORK_DIR/wheels}"

# Checkout builds compile the static sandbox connector. Release sdists already
# carry it, so installing a published package never needs this toolchain.
if ! command -v go >/dev/null && [[ -z "${BEAM_VERIFIER_TUNNEL_BINARIES:-}" ]]; then
  case "$(uname -sm)" in
    'Linux x86_64')
      GO_ARCH=amd64
      GO_SHA256=ccfe7ae822d2c2f41f4fe7c956199967a4dac22d0ee0d2b2bfdb440aab3b20c5
      ;;
    'Linux aarch64')
      GO_ARCH=arm64
      GO_SHA256=3f4227ce7b206a513e794f1393adb473a07b46e94d18bd15d1c684bbb7319797
      ;;
    *)
      echo 'error: install Go 1.26+ before running checkout CI' >&2
      exit 1
      ;;
  esac
  uv run --no-project --python 3.12 python - "$GO_ARCH" "$WORK_DIR/go.tar.gz" <<'PYTHON'
import shutil
import sys
import urllib.request

with urllib.request.urlopen(f"https://go.dev/dl/go1.26.10.linux-{sys.argv[1]}.tar.gz", timeout=60) as source:
    with open(sys.argv[2], "wb") as target:
        shutil.copyfileobj(source, target)
PYTHON
  echo "$GO_SHA256  $WORK_DIR/go.tar.gz" | sha256sum --check --status
  tar -xzf "$WORK_DIR/go.tar.gz" -C "$WORK_DIR"
  export PATH="$WORK_DIR/go/bin:$PATH"
fi

if command -v go >/dev/null; then
  go -C beam_verifier/benchmarks/proxies/connector vet ./...
fi

uv sync --locked --extra dev --python 3.12
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync mypy --cache-dir "$WORK_DIR/mypy"
# Source discovery has a different contract in an editable installation.
uv run --no-sync pytest -q -p no:cacheprovider tests "$@"
# Build the wheel from the sdist so both release artifacts contain usable source.
uv build --out-dir "$WHEEL_DIR"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps --reinstall "$WHEEL_DIR"/*.whl
# Run outside the checkout so a flat source package cannot shadow the wheel.
cp -R tests pyproject.toml "$WORK_DIR/"
cd "$WORK_DIR"
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q -p no:cacheprovider -m 'not source_checkout' tests "$@"
