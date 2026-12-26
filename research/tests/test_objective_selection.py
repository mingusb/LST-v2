"""Low-cost audit of training objectives on archived values. No model import."""
import csv
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
BOARD=ROOT/"viewer/data/controllers"
spec=importlib.util.spec_from_file_location("lst_objectives",ROOT/"src/lrt/objectives.py")
obj=importlib.util.module_from_spec(spec)
spec.loader.exec_module(obj)


class Selection(unittest.TestCase):
    def test_measured_membership(self):
        doc=json.loads((BOARD/"zones.json").read_text(encoding="utf8"))
        fits=[r for name in ("camera","mixed") for r in doc[name].values()]
        self.assertEqual(sorted(r["n"] for r in fits),[3840]*3+[6960]*3)
        self.assertEqual(len(doc["names"]),50)
        by_range=[]
        camera=[]
        for j in range(50):
            self.assertEqual(int(doc["names"][j][:2]),j+1)
            for row in fits:
                self.assertEqual(row["outside"][j],row["below"][j]+row["above"][j])
                self.assertEqual(row["outside"][j]==0,
                    doc["lower"][j]<=row["minimum"][j]<=row["maximum"][j]<=doc["upper"][j])
                self.assertEqual(row["misses"][j]==0,row["worst"][j]<=doc["tolerance"])
            if all(r["outside"][j]==0 for r in fits):
                by_range.append(j+1)
            if all(r["misses"][j]==0 for r in doc["camera"].values()):
                camera.append(j+1)
        self.assertEqual(tuple(camera),obj.objective_rows("fixed38"))
        self.assertEqual(tuple(by_range),obj.objective_rows("zone29"))

    def test_full_audit_stays_visible(self):
        with (BOARD/"fresh.csv").open(encoding="utf-8-sig",newline="") as stream:
            original=[r for r in csv.DictReader(stream) if r["method"]=="reserve" and r["policy"]=="path_moments"]
        self.assertEqual(len(original),150)
        for fit in ("101","202","303"):
            measured=tuple(int(r["metric"][:2]) for r in original if r["seed"]==fit and r["held at 1e-5"]=="True")
            self.assertEqual(obj.FIXED_ROWS,measured)

    def test_gradient_and_controller_rows(self):
        dense=(10,16,17,24,25,26,27,28,29,30,31,32,35,36,41,42,43,45,47,48)
        control=(27,28,35,36,41,42,45)
        self.assertEqual(obj.path_rows(dense),dense)
        self.assertEqual(obj.path_rows(dense,"fixed38"),(27,28,32,35,36,41,42,45))
        self.assertEqual(obj.path_rows(dense,"zone29"),(27,28,32,45))
        self.assertEqual(obj.path_rows(control,"zone29"),(27,28,45))
        self.assertEqual(obj.path_rows(control,"fixed38"),control)
        for name,count in (("all50",50),("fixed38",38),("zone29",29)):
            selected=obj.objective_indices(name)
            self.assertEqual(len(selected),count)
            self.assertEqual(obj.objective_rows(name),tuple(i+1 for i in selected))
            self.assertEqual(len(set(selected)),count)
        self.assertEqual(obj.objective_indices(count=17),tuple(range(17)))

    def test_rejected_configuration(self):
        for ids in ([0],[9],[4,4],[],[-1],[50]):
            with self.assertRaises(ValueError):
                obj.objective_indices("zone29",requested=ids)
        with self.assertRaises(ValueError):
            obj.objective_indices("fixed38",17)
        with self.assertRaises(ValueError):
            obj.objective_rows("automatic")


if __name__=="__main__":
    unittest.main()
