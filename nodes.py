import os
import numpy as np
import torch
from io import BytesIO
from pathlib import Path
from PIL import Image

import folder_paths

# Mesh-handling deps — optional. Hy3DLoadImageFromURL works without them.
_MESH_AVAILABLE = False
try:
    import trimesh as Trimesh
    from comfy_extras.nodes_hunyuan3d import MESH
    _MESH_AVAILABLE = True
except ImportError as e:
    print(
        f"[ComfyUI-Hunyuan3D] mesh deps unavailable ({e}); "
        "Hy3DLoadImageFromURL still active."
    )


class Hy3DLoadImageFromURL:
    """Load an image directly from a URL, bypassing ComfyUI's local-file validation."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "url": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "load"
    CATEGORY = "Hunyuan3D"

    def load(self, url):
        import requests

        if not url.strip():
            blank = np.ones((512, 512, 3), dtype=np.float32)
            image = torch.from_numpy(blank).unsqueeze(0)
            mask = torch.zeros((1, 512, 512), dtype=torch.float32)
            return (image, mask)

        response = requests.get(url.strip(), timeout=30)
        response.raise_for_status()

        img = Image.open(BytesIO(response.content)).convert("RGBA")
        arr = np.array(img).astype(np.float32) / 255.0

        # IMAGE: [1, H, W, 3] RGB float32 0–1
        image = torch.from_numpy(arr[:, :, :3]).unsqueeze(0)
        # MASK: [1, H, W] ComfyUI convention — 0 = opaque, 1 = transparent
        mask = torch.from_numpy(1.0 - arr[:, :, 3]).unsqueeze(0)

        return (image, mask)


class Hy3DMeshToTrimesh:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mesh": ("MESH",),
            }
        }

    RETURN_TYPES = ("TRIMESH",)
    OUTPUT_TOOLTIPS = ("TRIMESH object containing vertices and faces as numpy arrays.",)
    FUNCTION = "load"
    CATEGORY = "Hunyuan3D"
    DESCRIPTION = "Converts a ComfyUI MESH object to a trimesh object."

    def load(self, mesh):
        mesh_output = Trimesh.Trimesh(mesh.vertices[0], mesh.faces[0])
        return (mesh_output,)


class Hy3DUVUnwrapMesh:
    """UV-unwraps a mesh with xatlas so it has a single chart atlas ready for texture painting/baking."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "trimesh": ("TRIMESH",),
            },
        }

    RETURN_TYPES = ("TRIMESH",)
    OUTPUT_TOOLTIPS = ("Trimesh with per-vertex UV coordinates from an xatlas chart unwrap.",)
    FUNCTION = "unwrap"
    CATEGORY = "Hunyuan3D"
    DESCRIPTION = "UV-unwraps a mesh with xatlas, producing a single chart atlas so it can be exported with a texture."

    def unwrap(self, trimesh):
        import xatlas

        vertices = np.asarray(trimesh.vertices, dtype=np.float32)
        faces = np.asarray(trimesh.faces, dtype=np.uint32)

        vmapping, indices, uvs = xatlas.parametrize(vertices, faces)

        out = Trimesh.Trimesh(
            vertices=vertices[vmapping],
            faces=indices,
            process=False,
        )
        out.visual = Trimesh.visual.TextureVisuals(uv=uvs)
        return (out,)


class Hy3DSaveTrimesh:
    _FORMATS = ["glb", "obj", "ply", "stl", "3mf", "dae"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "trimesh": ("TRIMESH",),
                "filename_prefix": ("STRING", {"default": "3D/Hunyuan3D"}),
                "file_format": (Hy3DSaveTrimesh._FORMATS,),
            },
            "optional": {
                "also_save": (["none"] + Hy3DSaveTrimesh._FORMATS, {"default": "none"}),
                "save_file": ("BOOLEAN", {"default": True, "label_on": "output", "label_off": "temp"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("file_path", "also_path")
    FUNCTION = "process"
    CATEGORY = "Hunyuan3D"
    OUTPUT_NODE = True
    DESCRIPTION = "Export trimesh object to one or two model files simultaneously"

    def process(self, trimesh, filename_prefix, file_format, also_save="none", save_file=True):
        save_dir = folder_paths.get_output_directory() if save_file else folder_paths.get_temp_directory()
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, save_dir
        )

        def write(fmt):
            path = Path(full_output_folder, f"{filename}_{counter:05}_.{fmt}")
            path.parent.mkdir(parents=True, exist_ok=True)
            trimesh.export(str(path), file_type=fmt)
            print(f"[Hy3DSaveTrimesh] wrote {fmt.upper()} -> {path} ({path.stat().st_size} bytes)")
            return str(Path(subfolder) / f"{filename}_{counter:05}_.{fmt}")

        primary_path = write(file_format)
        also_path = write(also_save) if also_save != "none" and also_save != file_format else ""

        return (primary_path, also_path)


NODE_CLASS_MAPPINGS = {
    "Hy3DLoadImageFromURL": Hy3DLoadImageFromURL,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Hy3DLoadImageFromURL": "Load Image From URL (Hunyuan3D)",
}

if _MESH_AVAILABLE:
    NODE_CLASS_MAPPINGS.update({
        "Hy3DMeshToTrimesh": Hy3DMeshToTrimesh,
        "Hy3DUVUnwrapMesh": Hy3DUVUnwrapMesh,
        "Hy3DSaveTrimesh": Hy3DSaveTrimesh,
    })
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "Hy3DMeshToTrimesh": "Mesh to Trimesh",
        "Hy3DUVUnwrapMesh": "UV Unwrap Mesh",
        "Hy3DSaveTrimesh": "Save Trimesh",
    })
