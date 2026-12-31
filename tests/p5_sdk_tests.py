#!/usr/bin/env python3
"""Native SDK acceptance, temporary fixtures only, no network, no GPU usage."""
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from meshyni.sdk import Meshyni, MeshyniError


class SDK(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.api = Meshyni(self.root, executable=os.environ.get("MESHYNI_TEST_BIN", str(REPO / "build-p5/meshyni")))
        (self.root / "triangle.obj").write_text("o Delta\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    def error(self, code, op, **kw):
        with self.assertRaises(MeshyniError) as ctx:
            self.api.call(op, **kw)
        self.assertEqual(ctx.exception.to_dict()["error"]["code"], code)

    def test_inspect_convert_validate(self):
        r = self.api.inspect("triangle.obj")
        self.assertEqual((r["operation"], r["data"]["triangle_count"]),("inspect", 1))
        self.assertEqual(self.api.convert("triangle.obj","scene.json")["outputs"], ["scene.json"])
        self.assertTrue(self.api.validate("scene.json")["data"]["valid"])
        self.assertEqual(self.api.inspect("scene.json")["data"]["triangle_count"],1)
        self.error("already_exists","convert",asset="triangle.obj",output="scene.json")

    def test_native_previews_and_sequence(self):
        self.api.convert("triangle.obj","scene.json")
        r=self.api.render("scene.json","small.ppm",32,24)
        self.assertTrue((self.root/r["outputs"][0]).read_bytes().startswith(b"P6"))
        r=self.api.trace_quality("scene.json","trace.png",32,24,1,1,"cpu","off")
        self.assertEqual(r["data"]["width"],32)
        self.assertEqual((self.root/"trace.png").read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
        r=self.api.sequence(["scene.json"],"frames",32,24)
        self.assertEqual(r["data"]["rendered"],1)
        self.assertTrue(list((self.root/"frames").rglob("*.ppm")))
        self.error("already_exists","sequence",frames=["scene.json"],output="frames",width=32,height=24)

    def test_pose_and_physics(self):
        shutil.copyfile(REPO/"examples/p3_demo/beacon_bot.glb",self.root/"beacon.glb")
        self.assertTrue(self.api.rig_inspect("beacon.glb")["data"])
        self.assertGreater(self.api.pose("beacon.glb","@rest",0,"rest.json")["data"]["triangles"],0)
        self.assertEqual(self.api.sim_drop("drop.json",steps=4)["data"]["scenario"],"rigid_drop")

    def test_material_links_stay_valid(self):
        (self.root/"sub").mkdir()
        (self.root/"t.ppm").write_bytes(b"P6\n1 1\n255\n\x80\x80\x80")
        (self.root/"m.mtl").write_text("newmtl dye\nKd 1 1 1\nmap_Kd t.ppm\n")
        (self.root/"textured.obj").write_text(
            "mtllib m.mtl\no Mesh\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\nusemtl dye\nf 1/1 2/2 3/3\n")
        self.api.convert("textured.obj","textured.json")
        self.error("asset_dependency","convert",asset="textured.obj",output="sub/textured.json")
        self.assertFalse((self.root/"sub/textured.json").exists())

    def test_bounds_and_scope(self):
        for name in ("../triangle.obj", str(self.root/"triangle.obj"), "a/../triangle.obj",
                     "./triangle.obj", "x//y.obj", "file:///tmp/a.obj", "--help", "x\x00.obj"):
            self.error("invalid_path","inspect",asset=name)
        self.error("unknown_operation","_run",args=["doctor"])
        self.error("invalid_argument","inspect",asset="triangle.obj",flags=["--help"])
        self.error("invalid_argument","render",asset="triangle.obj",output="a.ppm",width=True)
        self.error("resource_limit","trace_quality",asset="triangle.obj",output="a.png",
                   width=1024,height=1024,spp=64)
        self.error("invalid_argument","sequence",frames=["scene.json"]*97,output="no")
        (self.root/"alias.obj").symlink_to(self.root/"triangle.obj")
        (self.root/"sub").symlink_to(self.root,target_is_directory=True)
        self.error("invalid_path","inspect",asset="alias.obj")
        self.error("invalid_path","render",asset="triangle.obj",output="sub/output.ppm")
        (self.root/"bad.obj").write_text("v apples oranges grapes\nf 1 1 1\n")
        self.error("native_error","render",asset="bad.obj",output="none.ppm")
        self.assertFalse((self.root/"none.ppm").exists())
        self.assertFalse(list(self.root.glob(".meshyni-sdk-*")))

    def test_timeout_preserves_destination(self):
        # Trusted test host supplies an intentionally slow worker; no subprocess
        # started by that worker, no shell, no GPU and no real scene processed.
        fixture=self.root/"slow-native-fixture"
        fixture.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(2)\n")
        fixture.chmod(0o700)
        slow=Meshyni(self.root,executable=str(fixture),timeout_s=.05)
        with self.assertRaises(MeshyniError) as caught:
            slow.render("triangle.obj","unfinished.ppm",8,8)
        self.assertEqual(caught.exception.code,"timeout")
        self.assertFalse((self.root/"unfinished.ppm").exists())
        self.assertFalse(list(self.root.glob(".meshyni-sdk-*")))

    def test_scene_authoring_inspection(self):
        batch={"version":1,"ops":[{"op":"material","name":"blue","base_color":[0.1,0.3,0.8]},
                                  {"op":"box","name":"crate","size":[1,1,1],"material":"blue"},
                                  {"op":"transform","node":"crate","translation":[0,0.5,0]}]}
        (self.root/"edit.json").write_text(json.dumps(batch))
        r=self.api.scene_edit("@new","edit.json","crate.json")
        self.assertEqual(r["outputs"],["crate.json"])
        self.assertEqual(r["data"]["output"],"crate.json")
        report=self.api.scene_inspect("crate.json")["data"]["report"]
        self.assertEqual(report["counts"]["triangles_unique"],12)
        self.assertEqual(report["world_bounds"],{"min":[-.5,0,-.5],"max":[.5,1,.5]})
        self.error("already_exists","scene_edit",asset="@new",batch="edit.json",output="crate.json")
        self.api.render("crate.json","crate.ppm",32,24)

    def test_native_prepare(self):
        shutil.copyfile(REPO/"examples/p3_demo/beacon_bot.glb",self.root/"beacon.glb")
        r=self.api.prepare_gltf("beacon.glb","prep")
        self.assertEqual(r["outputs"],["prep/prepared.gltf","prep/prepare-report.json"])
        self.assertEqual(self.api.rig_inspect(r["outputs"][0])["data"]["joint_count"],
                         self.api.rig_inspect("beacon.glb")["data"]["joint_count"])

if __name__=="__main__":
    unittest.main(verbosity=2)
