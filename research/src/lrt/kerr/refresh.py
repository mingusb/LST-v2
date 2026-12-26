"""Recover a delayed state from independently perturbed grid coordinates.

There is no phase counter, target value, reference trace or clean skip path.
Only the incoming register and sensor value are available to the decoder.
"""
import torch
from torch import nn

from .. import clocked,refresh
from .clocked import Register


class Refresh(nn.Module):
    def __init__(self,device="cuda",dtype=torch.float64):
        super().__init__()
        if torch.device(device).type!="cuda":
            raise ValueError("Use a CUDA device for the protected return")
        if dtype not in (torch.float32,torch.float64):
            raise ValueError("Choose float32 or float64")
        def add(name,array):
            self.register_buffer(name,torch.as_tensor(array,device=device,dtype=dtype))
        op=refresh.protected(clocked,restore=True)
        add("source",op.first)
        add("bias",op.bias/clocked.UNIT)
        add("previous",op.last)
        for key,turns in (("turn",True),("copy",False)):
            matrix=refresh.protected(clocked,turns=turns)
            add(key,matrix.last)
        self.eval().requires_grad_(False)

    def prepare(self,packet):
        if (packet.ndim!=2 or packet.shape[1]!=100 or packet.device!=self.source.device
                or packet.dtype!=self.source.dtype):
            raise ValueError("Expected a CUDA batch of 99 state values and one input")
        # Postpone the common factors 1/96 and 1/128 until the final sum.
        # ReLU is positively homogeneous and the input unit is dyadic.
        return torch.relu(torch.nn.functional.linear(packet,self.source,self.bias))

    def decode(self,z,table):
        # Difference the two hinges of a gate before multiplying by the
        # template. Sum the three parts of each scalar separately.
        gate=z[:,:256:2]-z[:,1:256:2]
        signal=gate@table[:,:256:2].T
        group=z[:,256:].reshape(len(z),4,12)
        row=torch.stack((group[:,:,0]-group[:,:,1],group[:,:,2]-group[:,:,3],
                         group[:,:,4]-group[:,:,7],group[:,:,5]-group[:,:,6],
                         group[:,:,8]-group[:,:,11],group[:,:,9]-group[:,:,10]),-1)
        cols=table[:,256:].reshape(99,4,12)[:,:,(0,2,4,5,8,9)]
        return (signal+row.flatten(1)@cols.flatten(1).T)/(96*128)

    def forward(self,packet,*,turns=False):
        return self.decode(self.prepare(packet),self.turn if turns else self.copy)

    def read(self,packet):
        q=self.decode(self.prepare(packet),self.previous)
        return packet[:,-1]>0,Register(q[:,:96],q[:,96:])

    def step(self,network,packet,*,turns=False):
        bit,reg=self.read(packet)
        return network(bit,reg,turns=turns)
