"""Verify Blender's background renderer; not a reconstructed asset."""
import bpy
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=False)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 8
scene.render.resolution_x = 320
scene.render.resolution_y = 240
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = str(Path('outputs/setup/blender_smoke.png').resolve())
bpy.ops.render.render(write_still=True)
print('BLENDER_RENDER_OK', bpy.app.version_string)
