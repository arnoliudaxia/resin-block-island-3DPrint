"""把树脂块微缩岛屿导出为 GLB (只含模型: 树脂块/地形/岩石/植被/气泡; 不含地面、灯光、相机).

用法: blender -b resin_island.blend --python export_glb.py
"""
import bpy

OUT = "C:/Users/yifei/pi-cwd/20261210/resin_island.glb"
names = ("ResinBlock", "Terrain", "Rocks", "Vegetation", "Bubbles")

for o in bpy.data.objects:
    o.select_set(False)
for nm in names:
    bpy.data.objects[nm].select_set(True)
bpy.context.view_layer.objects.active = bpy.data.objects["ResinBlock"]

bpy.ops.export_scene.gltf(
    filepath=OUT,
    export_format='GLB',
    use_selection=True,
    export_yup=True,
    export_apply=False,
    export_texcoords=True,
    export_normals=True,
    export_tangents=False,
    export_materials='EXPORT',
    export_image_format='AUTO',
    export_vertex_color='MATERIAL',
    export_all_vertex_colors=False,
    export_active_vertex_color_when_no_material=False,
    export_cameras=False,
    export_lights=False,
    export_animations=False,
    export_extras=False,
    export_draco_mesh_compression_enable=False,
)
print("EXPORTED", OUT, names)
