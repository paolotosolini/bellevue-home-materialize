#!/bin/zsh
# Build align/.venv from requirements.txt. On macOS without Homebrew, the open3d
# wheel references /opt/homebrew/opt/libusb; relink it to the pip-shipped libusb.
set -euo pipefail
HERE="${0:A:h}"
python3 -m venv "$HERE/.venv"
"$HERE/.venv/bin/pip" install -q --upgrade pip
"$HERE/.venv/bin/pip" install -q -r "$HERE/requirements.txt"

SP=$("$HERE/.venv/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
O3D="$SP/open3d"
LIB=$(ls "$O3D"/libOpen3D.*.dylib 2>/dev/null | head -1 || true)
if [[ -n "$LIB" ]] && otool -L "$LIB" | grep -q /opt/homebrew/opt/libusb; then
  cp "$SP/libusb_package/libusb-1.0.dylib" "$O3D/libusb-1.0.0.dylib"
  install_name_tool -id @rpath/libusb-1.0.0.dylib "$O3D/libusb-1.0.0.dylib"
  install_name_tool -change /opt/homebrew/opt/libusb/lib/libusb-1.0.0.dylib \
    @loader_path/libusb-1.0.0.dylib "$LIB"
  codesign -f -s - "$O3D/libusb-1.0.0.dylib" "$LIB"
fi
"$HERE/.venv/bin/python" -c "import open3d, numpy, scipy, matplotlib; print('env ok, open3d', open3d.__version__)"
