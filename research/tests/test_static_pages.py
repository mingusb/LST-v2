from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location

import numpy as np


def script(name):
    spec=spec_from_file_location(name,Path(__file__).parents[1]/"scripts"/(name+".py"))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_upload_representation_restores_32_bit_values():
    curves=script("pack_curves")
    x=np.random.default_rng(5541).normal(size=(6000,64)).astype("<f4")
    x[0,:7]=[0.,-0.,1.27e-29,-1.e-13,244.25,-399.,1.e5]
    encoded,power,order=curves.packet(x)
    y=curves.reconstruct(encoded,power,order)
    assert y.dtype==x.dtype and y.shape==x.shape and y.tobytes()==x.tobytes()
