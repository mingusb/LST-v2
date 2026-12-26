"""Check calibration and device propagation without importing the model."""
import ast
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"src/lrt/kerr"
spec=importlib.util.spec_from_file_location("device_plan",HERE/"device_plan.py")
plan=importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class DevicePlan(unittest.TestCase):
    def test_frozen_reference_is_independent_of_execution(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            cpu=(root/"retention_dev/report.json","cpu")
            gpu=(root/"retention_cuda_dev/report.json","cuda")
            self.assertEqual(plan.reference_path(root,"cuda"),cpu)
            self.assertEqual(plan.reference_path(root,"cuda",pinned="cuda"),gpu)
            gpu[0].parent.mkdir()
            gpu[0].touch()
            self.assertEqual(plan.reference_path(root,"cuda"),gpu)
            self.assertEqual(plan.reference_path(root,"cuda:1"),(gpu[0],"cuda:1"))
            self.assertEqual(plan.reference_path(root,"cuda",pinned="cpu"),cpu)
            self.assertEqual(plan.reference_path(root,"cpu"),cpu)
            with self.assertRaises(ValueError):
                plan.reference_path(root,"fallback")
            self.assertEqual(plan.readout_root(root,"cpu"),root)
            self.assertEqual(plan.readout_root(root,"cuda:1"),root/"cuda_1")

    def test_reject_device_and_reference_drift(self):
        legacy=dict(device="cpu",calibration="1")
        plan.check_reference(legacy,"cpu","cpu","1")
        modern=dict(legacy,device="cuda",calibration_device="cpu")
        plan.check_reference(modern,"cuda","cpu","1")
        for args in (("cpu","cpu","1"),("cuda","cuda","1"),("cuda","cpu","2")):
            with self.assertRaises(ValueError):
                plan.check_reference(modern,*args)

    def test_bind_new_heads_and_training_features(self):
        plan.check_binding({},dict(device="cpu"))
        gpu=dict(device="cuda",calibration_sha256="2")
        plan.check_binding(dict(calibration_device="cuda",calibration_sha256="2"),gpu)
        for record in ({},dict(calibration_device="cuda",calibration_sha256="3"),
                       dict(calibration_device="cpu",calibration_sha256="2")):
            with self.assertRaises(ValueError):
                plan.check_binding(record,gpu)

    def test_control_follows_device_in_paired_audits(self):
        for name in ("controlled_twins","fresh_camera","check_recovery"):
            path=ROOT/"scripts"/(name+".py")
            tree=ast.parse(path.read_text(encoding="utf8"))
            calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
            activations=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=="activate"]
            self.assertTrue(activations)
            for call in activations:
                kw={k.arg:ast.unparse(k.value) for k in call.keywords}
                self.assertIn(kw["device"],("device","a.device"),name)
            device=[n for n in calls if isinstance(n.func,ast.Attribute) and
                    n.func.attr=="add_argument" and n.args and
                    isinstance(n.args[0],ast.Constant) and n.args[0].value=="--device"]
            default,=[k.value.value for call in device for k in call.keywords if k.arg=="default"]
            self.assertEqual(default,"cuda")
            self.assertNotIn("x=x.cpu()",path.read_text(encoding="utf8"))
        for name in ("controlled_twins","report_twins"):
            self.assertIn("memory_v3",(ROOT/"scripts"/(name+".py")).read_text(encoding="utf8"))

    def test_control_follows_each_film(self):
        for f in [HERE/(name+".py") for name in ("inference","detail_train","native")]+[
                ROOT/"scripts"/(name+".py") for name in ("check_control_movie","train_detail","verify_film")]:
            tree=ast.parse(f.read_text(encoding="utf8"))
            calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Name) and node.func.id=="activate"]
            self.assertTrue(calls,f.name)
            for call in calls:
                kw={k.arg:ast.unparse(k.value) for k in call.keywords}
                self.assertIn(kw.get("device"),("device","args.device"),f.name)
        source=ast.parse((HERE/"live.py").read_text(encoding="utf8"))
        law=next(k for k in source.body if isinstance(k,ast.ClassDef) and k.name=="CameraLaw")
        self.assertFalse(any(isinstance(x,ast.Attribute) and x.attr in ("cpu","to","cuda")
                             for x in ast.walk(law)))
        self.assertEqual(sum(isinstance(x,ast.Attribute) and x.attr=="_check_device"
                             for x in ast.walk(law)),2)


if __name__=="__main__":
    unittest.main()
