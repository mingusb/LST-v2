import pytest
import torch
from lrt.kerr.geometry import camera
from lrt.kerr.scattering import RETRO,PRO,flyby,target_ray


@pytest.mark.parametrize("config",[RETRO,PRO])
def test_escaping_camera_against_cartesian_solver(config):
    torch.set_num_threads(1)
    f,pitch,stats=flyby(frames=80,config=config)
    assert stats["hamiltonian_error"]<2.e-4
    assert stats["max_mass_shell_error"]<1.e-6
    assert stats["periapsis"]>float(f.horizon[0]) and stats["crossings"]==0
    assert stats["first_frame_inside"] is None
    assert abs(float(f.pose[0,-1,0])-config.radius)<1.e-6
    assert stats["azimuth_turns"]*(90.-config.inclination)>0.
    assert pitch.shape==f.yaw.shape and f.yaw.diff(dim=1).abs().max()<.42
    yaw,pitch=target_ray(f.state[0],f.a)
    rays=camera(f.state[0],f.a,f.roll[0],yaw,1,1,pitch=pitch)[:,0,0]
    l=torch.linalg.cross(f.state[0,:,1:4],rays[:,1:4])
    assert rays[:,0].min()>0. and l[:,2].abs().max()<1.e-10
