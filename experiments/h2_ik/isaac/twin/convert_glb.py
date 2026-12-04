"""Convert a GLB to USD with Isaac Sim's asset converter.

Run from h2_ik/: isaac/run61.sh isaac/twin/convert_glb.py INPUT.glb OUTPUT.usd
"""
import asyncio
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("omni.kit.asset_converter")
app.update()

import omni.kit.asset_converter as ac  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402


async def convert(src, dst):
    context = ac.AssetConverterContext()
    context.use_meter_as_world_unit = True
    context.embed_textures = True
    context.ignore_materials = False
    task = ac.get_instance().create_converter_task(src, dst, None, context)
    if not await task.wait_until_finished():
        raise RuntimeError(f"GLB conversion failed: {task.get_status()} {task.get_error_message()}")
    stage = Usd.Stage.Open(dst)
    if stage is None:
        raise RuntimeError(f"converter did not produce a readable USD: {dst}")
    print(f"converted {src} -> {dst}; upAxis={UsdGeom.GetStageUpAxis(stage)}; "
          f"metersPerUnit={UsdGeom.GetStageMetersPerUnit(stage)}; "
          f"defaultPrim={stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else 'none'}", flush=True)


try:
    asyncio.get_event_loop().run_until_complete(convert(sys.argv[1], sys.argv[2]))
finally:
    app.close()
