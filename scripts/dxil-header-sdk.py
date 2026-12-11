# dxil-header-sdk.py <name> <Symbol> [<out_name> -D X=1 ...]: compile shaders/ggml_d3d12_<name>.hlsl with the Windows SDK dxc
# (cs_6_4, -denorm preserve) into shaders/generated/ggml_d3d12_<name>_dxil.h. Stopgap while the
# pinned dxc 1.9.2609 of compile-shaders.py is not installed; regenerate with that script before upstreaming.
import hashlib, subprocess, sys, os
name, sym = sys.argv[1], "kGgmlD3d12" + sys.argv[2] + "Dxil"
oname, defs = (sys.argv[3], sys.argv[4:]) if len(sys.argv) > 3 else (name, [])
dxc = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
src = f"shaders/ggml_d3d12_{name}.hlsl"; out = f"shaders/generated/{name}.bin"
subprocess.run([dxc, "-nologo", "-T", "cs_6_4", "-E", "CSMain", "-denorm", "preserve", "-Fo", out, *defs, src], check=True)
b = open(out, "rb").read(); os.remove(out)
h = hashlib.sha256(open(src, "rb").read()).hexdigest()
rows = [", ".join(f"0x{x:02x}" for x in b[i:i + 16]) for i in range(0, len(b), 16)]
lines = ["// AUTO-GENERATED (SDK dxc 1.9.2602; repo pin is 1.9.2609, regenerate with scripts/compile-shaders.py).",
         f"// Source: {src} -denorm preserve (cs_6_4 CSMain)", f"// Source-SHA256: {h}", "#pragma once", "",
         "#include <cstddef>", "#include <cstdint>", "", f"static const uint8_t {sym}[] = {{",
         "    " + ",\n    ".join(rows), "};", f"static const size_t {sym}Size = {len(b)};", ""]
open(f"shaders/generated/ggml_d3d12_{oname}_dxil.h", "w", newline="\n").write("\n".join(lines))
print(oname, len(b))
