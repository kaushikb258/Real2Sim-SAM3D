"""Run with MUJOCO_GL=egl .sim-env/bin/python scripts/mujoco_smoke.py."""
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image

model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
<light pos="0 0 3"/><geom type="plane" size="2 2 .1"/>
<body pos="0 0 1"><freejoint/>
<geom type="sphere" size=".1" mass="1" rgba=".2 .4 .9 1"/>
</body></worldbody></mujoco>''')
data = mujoco.MjData(model)
for _ in range(500):
    mujoco.mj_step(model, data)
assert np.isfinite(data.qpos).all() and .08 < data.qpos[2] < .12
output = Path('outputs/setup/mujoco_smoke.png')
output.parent.mkdir(parents=True, exist_ok=True)
with mujoco.Renderer(model, 240, 320) as renderer:
    renderer.update_scene(data)
    pixels = renderer.render()
    assert pixels.std() > 1, 'Render is blank'
    Image.fromarray(pixels).save(output)
print('MuJoCo', mujoco.__version__, 'physics and EGL rendering passed')
