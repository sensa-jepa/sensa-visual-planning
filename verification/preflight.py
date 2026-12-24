"""Check local dependencies before joining the live queue."""
import os
import subprocess
from importlib.metadata import version


def check(kind):
    if kind == "ant" and version("scikit-learn") != "1.7.2":
        raise RuntimeError("The live AntMaze input requires scikit-learn==1.7.2. See CLIENT.md.")
    if kind in {"cube", "wall", "ant"} and os.getenv("MUJOCO_GL") == "osmesa":
        try:
            import numpy as np
            from OpenGL import GL, osmesa

            context = osmesa.OSMesaCreateContextExt(osmesa.OSMESA_RGBA, 24, 8, 0, None)
            if not context:
                raise RuntimeError("Cannot create OSMesa context")
            try:
                buffer = np.zeros((32, 32, 4), dtype=np.uint8)
                if not osmesa.OSMesaMakeCurrent(context, buffer, GL.GL_UNSIGNED_BYTE, 32, 32):
                    raise RuntimeError("Cannot bind OSMesa context")
            finally:
                osmesa.OSMesaDestroyContext(context)
        except Exception as error:
            raise RuntimeError("OSMesa initialization failed. Check the Linux setup in CLIENT.md.") from error
    try:
        subprocess.run(["gh", "api", "--hostname", "github.com", "user", "--silent"],
                       check=True, timeout=25, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Cannot reach GitHub. Check connectivity and gh auth status.") from error
